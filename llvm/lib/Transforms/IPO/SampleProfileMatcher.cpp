//===- SampleProfileMatcher.cpp - Sampling-based Stale Profile Matcher ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the SampleProfileMatcher used for stale
// profile matching.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/IPO/SampleProfileMatcher.h"
#include "IPOOptions.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/LongestCommonSequence.h"
#include <cstdlib>
#include <cstring>

using namespace llvm;
using namespace sampleprof;

#define DEBUG_TYPE "sample-profile-matcher"

STATISTIC(NumDirectProfileMatch,
          "Number of functions matched by demangled basename");

namespace llvm {


} // end namespace llvm

void SampleProfileMatcher::findIRAnchors(const Function &F,
                                         AnchorMap &IRAnchors) const {
  // For inlined code, recover the original callsite and callee by finding the
  // top-level inline frame. e.g. For frame stack "main:1 @ foo:2 @ bar:3", the
  // top-level frame is "main:1", the callsite is "1" and the callee is "foo".
  auto FindTopLevelInlinedCallsite = [](const DILocation *DIL) {
    assert((DIL && DIL->getInlinedAt()) && "No inlined callsite");
    const DILocation *PrevDIL = nullptr;
    do {
      PrevDIL = DIL;
      DIL = DIL->getInlinedAt();
    } while (DIL->getInlinedAt());

    LineLocation Callsite = FunctionSamples::getCallSiteIdentifier(
        DIL, FunctionSamples::ProfileIsFS);
    StringRef CalleeName = PrevDIL->getSubprogramLinkageName();
    return std::make_pair(Callsite, FunctionId(CalleeName));
  };

  auto GetCanonicalCalleeName = [](const CallBase *CB) {
    StringRef CalleeName = UnknownIndirectCallee;
    if (Function *Callee = CB->getCalledFunction())
      CalleeName = FunctionSamples::getCanonicalFnName(Callee->getName());
    return CalleeName;
  };

  // Extract profile matching anchors in the IR.
  for (auto &BB : F) {
    for (auto &I : BB) {
      DILocation *DIL = I.getDebugLoc();
      if (!DIL)
        continue;

      if (FunctionSamples::ProfileIsProbeBased) {
        if (auto Probe = extractProbe(I)) {
          // Flatten inlined IR for the matching.
          if (DIL->getInlinedAt()) {
            IRAnchors.emplace(FindTopLevelInlinedCallsite(DIL));
          } else {
            // Use empty StringRef for basic block probe.
            StringRef CalleeName;
            if (const auto *CB = dyn_cast<CallBase>(&I)) {
              // Skip the probe inst whose callee name is "llvm.pseudoprobe".
              if (!isa<IntrinsicInst>(&I))
                CalleeName = GetCanonicalCalleeName(CB);
            }
            LineLocation Loc = LineLocation(Probe->Id, 0);
            IRAnchors.emplace(Loc, FunctionId(CalleeName));
          }
        }
      } else {
        // TODO: For line-number based profile(AutoFDO), currently only support
        // find callsite anchors. In future, we need to parse all the non-call
        // instructions to extract the line locations for profile matching.
        if (!isa<CallBase>(&I) || isa<IntrinsicInst>(&I))
          continue;

        if (DIL->getInlinedAt()) {
          IRAnchors.emplace(FindTopLevelInlinedCallsite(DIL));
        } else {
          LineLocation Callsite = FunctionSamples::getCallSiteIdentifier(
              DIL, FunctionSamples::ProfileIsFS);
          StringRef CalleeName = GetCanonicalCalleeName(dyn_cast<CallBase>(&I));
          IRAnchors.emplace(Callsite, FunctionId(CalleeName));
        }
      }
    }
  }
}

void SampleProfileMatcher::findProfileAnchors(const FunctionSamples &FS,
                                              AnchorMap &ProfileAnchors) const {
  auto isInvalidLineOffset = [](uint32_t LineOffset) {
    return LineOffset & 0x8000;
  };

  auto InsertAnchor = [](const LineLocation &Loc, const FunctionId &CalleeName,
                         AnchorMap &ProfileAnchors) {
    auto Ret = ProfileAnchors.try_emplace(Loc, CalleeName);
    if (!Ret.second) {
      // For multiple callees, which indicates it's an indirect call, we use a
      // dummy name(UnknownIndirectCallee) as the indrect callee name.
      Ret.first->second = FunctionId(UnknownIndirectCallee);
    }
  };

  for (const auto &I : FS.getBodySamples()) {
    const LineLocation &Loc = I.first;
    if (isInvalidLineOffset(Loc.LineOffset))
      continue;

    const auto &CallTargets = I.second.getCallTargets();
    const bool HasSampledTarget =
        llvm::any_of(CallTargets, [](const auto &C) { return C.second != 0; });
    for (const auto &C : CallTargets) {
      // Zero-count targets remain meaningful in the profile, but should not
      // obscure a uniquely sampled callee when choosing a matching anchor.
      // Ignore them here when sampled targets exist; retain all-zero locations.
      if (HasSampledTarget && C.second == 0)
        continue;
      InsertAnchor(Loc, C.first, ProfileAnchors);
    }
  }

  for (const auto &I : FS.getCallsiteSamples()) {
    const LineLocation &Loc = I.first;
    if (isInvalidLineOffset(Loc.LineOffset))
      continue;

    const auto &Callees = I.second;
    const bool HasSampledCallee = llvm::any_of(
        Callees, [](const auto &C) { return C.second.getTotalSamples() != 0; });
    for (const auto &C : Callees) {
      // Apply the same anchor selection policy to inline callees, preserving
      // zero-sample frames in the profile.
      if (HasSampledCallee && C.second.getTotalSamples() == 0)
        continue;
      InsertAnchor(Loc, C.first, ProfileAnchors);
    }
  }
}

bool SampleProfileMatcher::anchorsMatch(const FunctionId &IRAnchor,
                                        const FunctionId &ProfileAnchor) const {
  // Check whether the callees at an already-aligned location are compatible.
  // An indirect IR call has no statically known callee, so any profiled target
  // is compatible. The reverse is not true: multiple sampled profile targets
  // cannot match a direct IR call. This is only a compatibility test; an
  // indirect anchor carries no callee identity and must not be used to
  // establish the location alignment itself.
  return IRAnchor == ProfileAnchor ||
         IRAnchor == FunctionId(UnknownIndirectCallee);
}

bool SampleProfileMatcher::functionHasProfile(const FunctionId &IRFuncName,
                                              Function *&FuncWithoutProfile) {
  FuncWithoutProfile = nullptr;
  auto R = FunctionsWithoutProfile.find(IRFuncName);
  if (R != FunctionsWithoutProfile.end())
    FuncWithoutProfile = R->second;
  return !FuncWithoutProfile;
}

bool SampleProfileMatcher::isProfileUnused(const FunctionId &ProfileFuncName) {
  // In post-link, the profiled function may have been optimized away from the
  // module. Check if the function name exists in the pseudo_probe descriptors.
  return (SymbolMap->find(ProfileFuncName) == SymbolMap->end()) &&
         (LTOPhase == ThinOrFullLTOPhase::ThinLTOPreLink ||
          !FunctionSamples::ProfileIsProbeBased ||
          !ProfileFuncName.isStringRef() ||
          (ProbeManager->getDesc(ProfileFuncName.stringRef()) == nullptr));
}

bool SampleProfileMatcher::functionMatchesProfile(
    const FunctionId &IRFuncName, const FunctionId &ProfileFuncName,
    bool FindMatchedProfileOnly) {
  if (IRFuncName == ProfileFuncName)
    return true;
  if (!SalvageUnusedProfile)
    return false;

  // If IR function doesn't have profile and the profile is unused, try
  // matching them.
  Function *IRFunc = nullptr;
  if (functionHasProfile(IRFuncName, IRFunc) ||
      !isProfileUnused(ProfileFuncName))
    return false;

  assert(FunctionId(IRFunc->getName()) != ProfileFuncName &&
         "IR function should be different from profile function to match");
  return functionMatchesProfile(*IRFunc, ProfileFuncName,
                                FindMatchedProfileOnly);
}

LocToLocMap
SampleProfileMatcher::longestCommonSequence(const AnchorList &AnchorList1,
                                            const AnchorList &AnchorList2,
                                            bool MatchUnusedFunction) {
  LocToLocMap MatchedAnchors;
  llvm::longestCommonSequence<LineLocation, FunctionId>(
      AnchorList1, AnchorList2,
      [&](const FunctionId &A, const FunctionId &B) {
        return functionMatchesProfile(
            A, B,
            !MatchUnusedFunction // Find matched function only
        );
      },
      [&](LineLocation A, LineLocation B) {
        MatchedAnchors.try_emplace(A, B);
      });
  return MatchedAnchors;
}

void SampleProfileMatcher::matchNonCallsiteLocs(
    const LocToLocMap &MatchedAnchors, const AnchorMap &IRAnchors,
    LocToLocMap &IRToProfileLocationMap) {
  auto UpdateMatching = [&](const LineLocation &From, const LineLocation &To) {
    // Skip the unchanged location mapping to save memory.
    if (From != To)
      IRToProfileLocationMap.insert_or_assign(From, To);
    else
      IRToProfileLocationMap.erase(From);
  };

  // Use function's beginning location as the initial anchor.
  int32_t LocationDelta = 0;
  SmallVector<LineLocation> LastMatchedNonAnchors;
  for (const auto &IR : IRAnchors) {
    const auto &Loc = IR.first;
    bool IsMatchedAnchor = false;
    // Match the anchor location in lexical order.
    auto R = MatchedAnchors.find(Loc);
    if (R != MatchedAnchors.end()) {
      const auto &Candidate = R->second;
      UpdateMatching(Loc, Candidate);
      LLVM_DEBUG(dbgs() << "Callsite with callee:" << IR.second.stringRef()
                        << " is matched from " << Loc << " to " << Candidate
                        << "\n");
      LocationDelta = Candidate.LineOffset - Loc.LineOffset;

      // Match backwards for non-anchor locations.
      // The locations in LastMatchedNonAnchors have been matched forwards
      // based on the previous anchor, split it evenly and overwrite the
      // second half based on the current anchor.
      for (size_t I = (LastMatchedNonAnchors.size() + 1) / 2;
           I < LastMatchedNonAnchors.size(); I++) {
        const auto &L = LastMatchedNonAnchors[I];
        uint32_t CandidateLineOffset = L.LineOffset + LocationDelta;
        LineLocation Candidate(CandidateLineOffset, L.Discriminator);
        UpdateMatching(L, Candidate);
        LLVM_DEBUG(dbgs() << "Location is rematched backwards from " << L
                          << " to " << Candidate << "\n");
      }

      IsMatchedAnchor = true;
      LastMatchedNonAnchors.clear();
    }

    // Match forwards for non-anchor locations.
    if (!IsMatchedAnchor) {
      uint32_t CandidateLineOffset = Loc.LineOffset + LocationDelta;
      LineLocation Candidate(CandidateLineOffset, Loc.Discriminator);
      UpdateMatching(Loc, Candidate);
      LLVM_DEBUG(dbgs() << "Location is matched from " << Loc << " to "
                        << Candidate << "\n");
      LastMatchedNonAnchors.emplace_back(Loc);
    }
  }
}

// Filter the non-call locations from IRAnchors and ProfileAnchors and write
// them into a list for random access later.
void SampleProfileMatcher::getFilteredAnchorList(
    const AnchorMap &IRAnchors, const AnchorMap &ProfileAnchors,
    AnchorList &FilteredIRAnchorsList, AnchorList &FilteredProfileAnchorList) {
  for (const auto &I : IRAnchors) {
    if (I.second.stringRef().empty())
      continue;
    FilteredIRAnchorsList.emplace_back(I);
  }

  for (const auto &I : ProfileAnchors)
    FilteredProfileAnchorList.emplace_back(I);
}

// Call target name anchor based profile fuzzy matching.
// Input:
// For IR locations, the anchor is the callee name of direct callsite; For
// profile locations, it's the call target name for BodySamples or inlinee's
// profile name for CallsiteSamples.
// Matching heuristic:
// First match all the anchors using the diff algorithm, then split the
// non-anchor locations between the two anchors evenly, first half are matched
// based on the start anchor, second half are matched based on the end anchor.
// For example, given:
// IR locations:      [1, 2(foo), 3, 5, 6(bar), 7]
// Profile locations: [1, 2, 3(foo), 4, 7, 8(bar), 9]
// The matching gives:
//   [1,    2(foo), 3,  5,  6(bar), 7]
//    |     |       |   |     |     |
//   [1, 2, 3(foo), 4,  7,  8(bar), 9]
// The output mapping: [2->3, 3->4, 5->7, 6->8, 7->9].
void SampleProfileMatcher::runStaleProfileMatching(
    const Function &F, const AnchorMap &IRAnchors,
    const AnchorMap &ProfileAnchors, LocToLocMap &IRToProfileLocationMap,
    bool RunCFGMatching, bool RunCGMatching) {
  if (!RunCFGMatching && !RunCGMatching)
    return;
  LLVM_DEBUG(dbgs() << "Run stale profile matching for " << F.getName()
                    << "\n");
  assert(IRToProfileLocationMap.empty() &&
         "Run stale profile matching only once per function");

  AnchorList FilteredProfileAnchorList;
  AnchorList FilteredIRAnchorsList;
  getFilteredAnchorList(IRAnchors, ProfileAnchors, FilteredIRAnchorsList,
                        FilteredProfileAnchorList);

  if (FilteredIRAnchorsList.empty() || FilteredProfileAnchorList.empty())
    return;

  if (FilteredIRAnchorsList.size() > Opts.salvage_stale_profile_max_callsites ||
      FilteredProfileAnchorList.size() >
          Opts.salvage_stale_profile_max_callsites) {
    LLVM_DEBUG(dbgs() << "Skip stale profile matching for " << F.getName()
                      << " because the number of callsites in the IR is "
                      << FilteredIRAnchorsList.size()
                      << " and in the profile is "
                      << FilteredProfileAnchorList.size() << "\n");
    return;
  }

  // Match the callsite anchors by finding the longest common subsequence
  // between IR and profile.
  // Define a match between two anchors as follows:
  // 1) The function names of anchors are the same.
  // 2) The similarity between the anchor functions is above a threshold if
  // RunCGMatching is set.
  // For 2), we only consider the anchor functions from IR and profile don't
  // appear on either side to reduce the matching scope. Note that we need to
  // use IR anchor as base(A side) to align with the order of
  // IRToProfileLocationMap.
  LocToLocMap MatchedAnchors =
      longestCommonSequence(FilteredIRAnchorsList, FilteredProfileAnchorList,
                            RunCGMatching /* Match unused functions */);

  // Scan through the matched anchors to make sure functions and profiles are
  // 1:1 mapped. If the profile has already been mapped to another function
  // during previous fuzzy matching, create a new profile with the same sample
  // counts and assumed to be pre-inlined.
  for (const auto &IR : IRAnchors) {
    bool ProfileConflicted = false;
    const auto &Loc = IR.first;
    Function *Callee = M.getFunction(IR.second.stringRef());
    if (!Callee)
      continue;
    FunctionId ProfAnchor;
    auto AnchorLoc = MatchedAnchors.find(Loc);
    if (AnchorLoc == MatchedAnchors.end()) {
      // Search within the module and find if we have conflicts in pre-matched
      // profiles for this anchor
      auto PreMatched = FuncToProfileNameMap.find(Callee);
      if (PreMatched == FuncToProfileNameMap.end())
        continue;
      ProfAnchor = PreMatched->second;
    } else {
      const auto &Prof = ProfileAnchors.find(AnchorLoc->second);
      if (Prof == ProfileAnchors.end())
        continue;
      ProfAnchor = Prof->second;
    }

    // Conflicting profile previously matched
    auto Cached = MatchedAnchorCache.find(ProfAnchor);
    if (Cached == MatchedAnchorCache.end())
      MatchedAnchorCache[ProfAnchor] = Callee;
    else if (Cached->second != Callee)
      ProfileConflicted = true;

    if (ProfileConflicted) {
      // Create a flattened profile using the IR function name to avoid profile
      // name conflicts
      const auto *FSForMatching = getFlattenedSamplesFor(ProfAnchor);
      if (!FSForMatching)
        FSForMatching = Reader.getSamplesFor(ProfAnchor.stringRef());
      if (!FSForMatching)
        continue;

      FunctionId NewAnchor(
          FunctionSamples::getCanonicalFnName(IR.second.stringRef()));
      auto R = FuncProfileMatchCache.find({Callee, NewAnchor});
      if (R != FuncProfileMatchCache.end() && R->second)
        continue;
      FunctionSamples &NewFS = FlattenedProfiles.create(NewAnchor);
      NewFS.merge(*FSForMatching);
      FuncToProfileNameMap[Callee] = NewAnchor;
      FuncProfileMatchCache[{Callee, NewAnchor}] = true;

      // Update profile in the sample profile reader
      SampleProfileMap &Profiles = Reader.getProfiles();
      SampleContext FContext(NewAnchor);
      auto Res = Profiles.try_emplace(FContext.getHashCode(), FContext, NewFS);
      FunctionSamples &FProfile = Res.first->second;
      FProfile.setContext(FContext);
    }
  }

  // CFG level matching:
  // Apply the callsite matchings to infer matching for the basic
  // block(non-callsite) locations and write the result to
  // IRToProfileLocationMap.
  if (RunCFGMatching)
    matchNonCallsiteLocs(MatchedAnchors, IRAnchors, IRToProfileLocationMap);
}

void SampleProfileMatcher::runOnFunction(Function &F) {
  // We need to use flattened function samples for matching.
  // Unlike IR, which includes all callsites from the source code, the callsites
  // in profile only show up when they are hit by samples, i,e. the profile
  // callsites in one context may differ from those in another context. To get
  // the maximum number of callsites, we merge the function profiles from all
  // contexts, aka, the flattened profile to find profile anchors.
  const auto *FSForMatching = getFlattenedSamplesFor(F);
  if (SalvageUnusedProfile && !FSForMatching) {
    // Apply the matching in place to find the new function's matched profile.
    auto R = FuncToProfileNameMap.find(&F);
    if (R != FuncToProfileNameMap.end()) {
      FSForMatching = getFlattenedSamplesFor(R->second);
      // Fallback for profiles loaded by functionMatchesProfileHelper but not
      // yet in FlattenedProfiles. This should be rare now that
      // functionMatchesProfileHelper flattens after loading.
      if (!FSForMatching && Opts.load_func_profile_for_cg_matching)
        FSForMatching = Reader.getSamplesFor(R->second.stringRef());
    }
  }
  if (!FSForMatching)
    return;

  // Anchors for IR. It's a map from IR location to callee name, callee name is
  // empty for non-call instruction and use a dummy name(UnknownIndirectCallee)
  // for unknown indrect callee name.
  AnchorMap IRAnchors;
  findIRAnchors(F, IRAnchors);
  // Anchors for profile. It's a map from callsite location to a set of callee
  // name.
  AnchorMap ProfileAnchors;
  findProfileAnchors(*FSForMatching, ProfileAnchors);

  // Compute the callsite match states for profile staleness report.
  if (Opts.report_profile_staleness || Opts.persist_profile_staleness)
    recordCallsiteMatchStates(F, IRAnchors, ProfileAnchors, nullptr);

  if (!SalvageStaleProfile)
    return;
  // For probe-based profiles, run matching only when profile checksum is
  // mismatched.
  bool ChecksumMismatch = FunctionSamples::ProfileIsProbeBased &&
                          !ProbeManager->profileIsValid(F, *FSForMatching);
  bool RunCFGMatching =
      !FunctionSamples::ProfileIsProbeBased || ChecksumMismatch;
  bool RunCGMatching = SalvageUnusedProfile;
  // For imported functions, the checksum metadata(pseudo_probe_desc) are
  // dropped, so we leverage function attribute(profile-checksum-mismatch) to
  // transfer the info: add the attribute during pre-link phase and check it
  // during post-link phase(see "profileIsValid").
  if (ChecksumMismatch && LTOPhase == ThinOrFullLTOPhase::ThinLTOPreLink)
    F.addFnAttr("profile-checksum-mismatch");

  // The matching result will be saved to IRToProfileLocationMap, create a
  // new map for each function.
  auto &IRToProfileLocationMap = getIRToProfileLocationMap(*FSForMatching);
  runStaleProfileMatching(F, IRAnchors, ProfileAnchors, IRToProfileLocationMap,
                          RunCFGMatching, RunCGMatching);
  // Find and update callsite match states after matching.
  if (RunCFGMatching &&
      (Opts.report_profile_staleness || Opts.persist_profile_staleness))
    recordCallsiteMatchStates(F, IRAnchors, ProfileAnchors,
                              &IRToProfileLocationMap);
}

void SampleProfileMatcher::recordCallsiteMatchStates(
    const Function &F, const AnchorMap &IRAnchors,
    const AnchorMap &ProfileAnchors,
    const LocToLocMap *IRToProfileLocationMap) {
  bool IsPostMatch = IRToProfileLocationMap != nullptr;
  auto &CallsiteMatchStates =
      FuncCallsiteMatchStates[FunctionSamples::getCanonicalFnName(F.getName())];

  auto MapIRLocToProfileLoc = [&](const LineLocation &IRLoc) {
    // IRToProfileLocationMap is null in pre-match phrase.
    if (!IRToProfileLocationMap)
      return IRLoc;
    const auto &ProfileLoc = IRToProfileLocationMap->find(IRLoc);
    if (ProfileLoc != IRToProfileLocationMap->end())
      return ProfileLoc->second;
    else
      return IRLoc;
  };

  for (const auto &I : IRAnchors) {
    // After fuzzy profile matching, use the matching result to remap the
    // current IR callsite.
    const auto &ProfileLoc = MapIRLocToProfileLoc(I.first);
    const auto &IRCalleeId = I.second;
    const auto &It = ProfileAnchors.find(ProfileLoc);
    if (It == ProfileAnchors.end())
      continue;
    const auto &ProfCalleeId = It->second;
    if (anchorsMatch(IRCalleeId, ProfCalleeId)) {
      auto It = CallsiteMatchStates.find(ProfileLoc);
      if (It == CallsiteMatchStates.end())
        CallsiteMatchStates.try_emplace(ProfileLoc, MatchState::InitialMatch);
      else if (IsPostMatch) {
        if (It->second == MatchState::InitialMatch)
          It->second = MatchState::UnchangedMatch;
        else if (It->second == MatchState::InitialMismatch)
          It->second = MatchState::RecoveredMismatch;
      }
    }
  }

  // Check if there are any callsites in the profile that does not match to any
  // IR callsites.
  for (const auto &I : ProfileAnchors) {
    const auto &Loc = I.first;
    assert(!I.second.stringRef().empty() && "Callees should not be empty");
    auto It = CallsiteMatchStates.find(Loc);
    if (It == CallsiteMatchStates.end())
      CallsiteMatchStates.try_emplace(Loc, MatchState::InitialMismatch);
    else if (IsPostMatch) {
      // Update the state if it's not matched(UnchangedMatch or
      // RecoveredMismatch).
      if (It->second == MatchState::InitialMismatch)
        It->second = MatchState::UnchangedMismatch;
      else if (It->second == MatchState::InitialMatch)
        It->second = MatchState::RemovedMatch;
    }
  }
}

void SampleProfileMatcher::countMismatchedFuncSamples(const FunctionSamples &FS,
                                                      bool IsTopLevel) {
  const auto *FuncDesc = ProbeManager->getDesc(FS.getGUID());
  // Skip the function that is external or renamed.
  if (!FuncDesc)
    return;

  if (ProbeManager->profileIsHashMismatched(*FuncDesc, FS)) {
    if (IsTopLevel)
      NumStaleProfileFunc++;
    // Given currently all probe ids are after block probe ids, once the
    // checksum is mismatched, it's likely all the callites are mismatched and
    // dropped. We conservatively count all the samples as mismatched and stop
    // counting the inlinees' profiles.
    MismatchedFunctionSamples += FS.getTotalSamples();
    return;
  }

  // Even the current-level function checksum is matched, it's possible that the
  // nested inlinees' checksums are mismatched that affect the inlinee's sample
  // loading, we need to go deeper to check the inlinees' function samples.
  // Similarly, count all the samples as mismatched if the inlinee's checksum is
  // mismatched using this recursive function.
  for (const auto &I : FS.getCallsiteSamples())
    for (const auto &CS : I.second)
      countMismatchedFuncSamples(CS.second, false);
}

void SampleProfileMatcher::countMismatchedCallsiteSamples(
    const FunctionSamples &FS) {
  auto It = FuncCallsiteMatchStates.find(FS.getFuncName());
  // Skip it if no mismatched callsite or this is an external function.
  if (It == FuncCallsiteMatchStates.end() || It->second.empty())
    return;
  const auto &CallsiteMatchStates = It->second;

  auto findMatchState = [&](const LineLocation &Loc) {
    auto It = CallsiteMatchStates.find(Loc);
    if (It == CallsiteMatchStates.end())
      return MatchState::Unknown;
    return It->second;
  };

  auto AttributeMismatchedSamples = [&](const enum MatchState &State,
                                        uint64_t Samples) {
    if (isMismatchState(State))
      MismatchedCallsiteSamples += Samples;
    else if (State == MatchState::RecoveredMismatch)
      RecoveredCallsiteSamples += Samples;
  };

  // The non-inlined callsites are saved in the body samples of function
  // profile, go through it to count the non-inlined callsite samples.
  for (const auto &I : FS.getBodySamples())
    AttributeMismatchedSamples(findMatchState(I.first), I.second.getSamples());

  // Count the inlined callsite samples.
  for (const auto &I : FS.getCallsiteSamples()) {
    auto State = findMatchState(I.first);
    uint64_t CallsiteSamples = 0;
    for (const auto &CS : I.second)
      CallsiteSamples += CS.second.getTotalSamples();
    AttributeMismatchedSamples(State, CallsiteSamples);

    if (isMismatchState(State))
      continue;

    // When the current level of inlined call site matches the profiled call
    // site, we need to go deeper along the inline tree to count mismatches from
    // lower level inlinees.
    for (const auto &CS : I.second)
      countMismatchedCallsiteSamples(CS.second);
  }
}

void SampleProfileMatcher::countMismatchCallsites(const FunctionSamples &FS) {
  auto It = FuncCallsiteMatchStates.find(FS.getFuncName());
  // Skip it if no mismatched callsite or this is an external function.
  if (It == FuncCallsiteMatchStates.end() || It->second.empty())
    return;
  const auto &MatchStates = It->second;
  [[maybe_unused]] bool OnInitialState =
      isInitialState(MatchStates.begin()->second);
  for (const auto &I : MatchStates) {
    TotalProfiledCallsites++;
    assert(
        (OnInitialState ? isInitialState(I.second) : isFinalState(I.second)) &&
        "Profile matching state is inconsistent");

    if (isMismatchState(I.second))
      NumMismatchedCallsites++;
    else if (I.second == MatchState::RecoveredMismatch)
      NumRecoveredCallsites++;
  }
}

void SampleProfileMatcher::countCallGraphRecoveredSamples(
    const FunctionSamples &FS,
    DenseSet<FunctionId> &CallGraphRecoveredProfiles) {
  if (CallGraphRecoveredProfiles.count(FS.getFunction())) {
    NumCallGraphRecoveredFuncSamples += FS.getTotalSamples();
    return;
  }

  for (const auto &CM : FS.getCallsiteSamples()) {
    for (const auto &CS : CM.second) {
      countCallGraphRecoveredSamples(CS.second, CallGraphRecoveredProfiles);
    }
  }
}

void SampleProfileMatcher::computeAndReportProfileStaleness() {
  if (!Opts.report_profile_staleness && !Opts.persist_profile_staleness)
    return;

  DenseSet<FunctionId> CallGraphRecoveredProfiles;
  if (SalvageUnusedProfile) {
    for (const auto &I : FuncToProfileNameMap) {
      CallGraphRecoveredProfiles.insert(I.second);
      if (GlobalValue::isAvailableExternallyLinkage(I.first->getLinkage()))
        continue;
      NumCallGraphRecoveredProfiledFunc++;
    }
  }

  // Count profile mismatches for profile staleness report.
  for (const auto &F : M) {
    if (skipProfileForFunction(F))
      continue;
    // As the stats will be merged by linker, skip reporting the metrics for
    // imported functions to avoid repeated counting.
    if (GlobalValue::isAvailableExternallyLinkage(F.getLinkage()))
      continue;
    const auto *FS = Reader.getSamplesFor(F);
    if (!FS)
      continue;
    TotalProfiledFunc++;
    TotalFunctionSamples += FS->getTotalSamples();

    if (SalvageUnusedProfile && !CallGraphRecoveredProfiles.empty())
      countCallGraphRecoveredSamples(*FS, CallGraphRecoveredProfiles);

    // Checksum mismatch is only used in pseudo-probe mode.
    if (FunctionSamples::ProfileIsProbeBased)
      countMismatchedFuncSamples(*FS, true);

    // Count mismatches and samples for calliste.
    countMismatchCallsites(*FS);
    countMismatchedCallsiteSamples(*FS);
  }

  if (Opts.report_profile_staleness) {
    if (FunctionSamples::ProfileIsProbeBased) {
      errs() << "(" << NumStaleProfileFunc << "/" << TotalProfiledFunc
             << ") of functions' profile are invalid and ("
             << MismatchedFunctionSamples << "/" << TotalFunctionSamples
             << ") of samples are discarded due to function hash mismatch.\n";
    }
    if (SalvageUnusedProfile) {
      errs() << "(" << NumCallGraphRecoveredProfiledFunc << "/"
             << TotalProfiledFunc << ") of functions' profile are matched and ("
             << NumCallGraphRecoveredFuncSamples << "/" << TotalFunctionSamples
             << ") of samples are reused by call graph matching.\n";
    }

    errs() << "(" << (NumMismatchedCallsites + NumRecoveredCallsites) << "/"
           << TotalProfiledCallsites
           << ") of callsites' profile are invalid and ("
           << (MismatchedCallsiteSamples + RecoveredCallsiteSamples) << "/"
           << TotalFunctionSamples
           << ") of samples are discarded due to callsite location mismatch.\n";
    errs() << "(" << NumRecoveredCallsites << "/"
           << (NumRecoveredCallsites + NumMismatchedCallsites)
           << ") of callsites and (" << RecoveredCallsiteSamples << "/"
           << (RecoveredCallsiteSamples + MismatchedCallsiteSamples)
           << ") of samples are recovered by stale profile matching.\n";
  }

  if (Opts.persist_profile_staleness) {
    LLVMContext &Ctx = M.getContext();
    MDBuilder MDB(Ctx);

    SmallVector<std::pair<StringRef, uint64_t>> ProfStatsVec;
    if (FunctionSamples::ProfileIsProbeBased) {
      ProfStatsVec.emplace_back("NumStaleProfileFunc", NumStaleProfileFunc);
      ProfStatsVec.emplace_back("TotalProfiledFunc", TotalProfiledFunc);
      ProfStatsVec.emplace_back("MismatchedFunctionSamples",
                                MismatchedFunctionSamples);
      ProfStatsVec.emplace_back("TotalFunctionSamples", TotalFunctionSamples);
    }

    if (SalvageUnusedProfile) {
      ProfStatsVec.emplace_back("NumCallGraphRecoveredProfiledFunc",
                                NumCallGraphRecoveredProfiledFunc);
      ProfStatsVec.emplace_back("NumCallGraphRecoveredFuncSamples",
                                NumCallGraphRecoveredFuncSamples);
    }

    ProfStatsVec.emplace_back("NumMismatchedCallsites", NumMismatchedCallsites);
    ProfStatsVec.emplace_back("NumRecoveredCallsites", NumRecoveredCallsites);
    ProfStatsVec.emplace_back("TotalProfiledCallsites", TotalProfiledCallsites);
    ProfStatsVec.emplace_back("MismatchedCallsiteSamples",
                              MismatchedCallsiteSamples);
    ProfStatsVec.emplace_back("RecoveredCallsiteSamples",
                              RecoveredCallsiteSamples);

    auto *MD = MDB.createLLVMStats(ProfStatsVec);
    auto *NMD = M.getOrInsertNamedMetadata("llvm.stats");
    NMD->addOperand(MD);
  }
}

void SampleProfileMatcher::findFunctionsWithoutProfile() {
  // TODO: Support MD5 profile.
  if (FunctionSamples::UseMD5)
    return;

  for (auto &F : M) {
    // Skip declarations, as even if the function can be matched, we have
    // nothing to do with it.
    if (F.isDeclaration())
      continue;

    StringRef CanonFName = FunctionSamples::getCanonicalFnName(F.getName());
    const auto *FS = getFlattenedSamplesFor(F);
    if (FS)
      continue;

    // Check the profile symbol list first (typically an O(log N) MD5 lookup)
    // so we avoid initializing the name-table lookup index when unnecessary.
    if (PSL && PSL->contains(CanonFName))
      continue;

    // For extended binary, functions fully inlined may not be loaded in the
    // top-level profile, so check the NameTable which has all symbol names
    // in the profile.
    if (Reader.contains(CanonFName))
      continue;

    // getFlattenedSamplesFor(F) honors sample-profile-suffix-elision-policy,
    // which can differ from getCanonicalFnName(F.getName()). If that alternate
    // name exists in the NameTable, materialize deferred declaration profiles
    // before concluding F has no flattened profile.
    if (Reader.hasDeferredDeclarations()) {
      StringRef AttrCanon = FunctionSamples::getCanonicalFnName(F);
      if (AttrCanon != CanonFName && Reader.contains(AttrCanon)) {
        flushDeferredDeclarations();
        if (getFlattenedSamplesFor(F))
          continue;
      }
    }

    LLVM_DEBUG(dbgs() << "Function " << CanonFName
                      << " is not in profile or profile symbol list.\n");
    FunctionsWithoutProfile[FunctionId(CanonFName)] = &F;
  }
}

namespace {

/// Reusable helper for extracting Itanium-demangled function basenames without
/// per-call heap allocations. The returned StringRef is valid until the next
/// call to get() or destruction.
class DemangledBaseNameHelper {
  ItaniumPartialDemangler Demangler;
  SmallString<256> InBuf;
  char *OutBuf = nullptr;
  size_t OutCap = 0;

public:
  DemangledBaseNameHelper() = default;
  DemangledBaseNameHelper(const DemangledBaseNameHelper &) = delete;
  DemangledBaseNameHelper &operator=(const DemangledBaseNameHelper &) = delete;
  ~DemangledBaseNameHelper() { std::free(OutBuf); }

  /// Return false when ItaniumPartialDemangler::getFunctionBaseName is
  /// guaranteed to return nullptr. FunctionEncoding is only produced for
  /// "_Z"/"__Z" symbols that are not special names ("G"/"T"); "___Z"/"____Z"
  /// produce SpecialName and "__alloc_token_" wraps in DotSuffix.
  static bool mayBeMangledFunction(StringRef FName) {
    if (FName.size() < 3 || FName[0] != '_')
      return false;
    size_t PrefixLen = 0;
    if (FName[1] == 'Z')
      PrefixLen = 2;
    else if (FName[1] == '_' && FName[2] == 'Z' && FName.size() >= 4)
      PrefixLen = 3;
    else
      return false;
    char Next = FName[PrefixLen];
    return Next != 'G' && Next != 'T';
  }

  StringRef get(StringRef FName, bool IsNullTerminated = false) {
    if (!mayBeMangledFunction(FName))
      return {};
    const char *CStr = nullptr;
    if (IsNullTerminated) {
      CStr = FName.data();
    } else {
      InBuf.assign(FName);
      CStr = InBuf.c_str();
    }
    if (Demangler.partialDemangle(CStr))
      return {};
    if (!OutBuf) {
      OutCap = 256;
      OutBuf = static_cast<char *>(std::malloc(OutCap));
      if (!OutBuf)
        OutCap = 0;
    }
    // getFunctionBaseName reads *N as the input capacity and overwrites *N with
    // the output length (including the trailing NUL). It may realloc OutBuf,
    // and returns nullptr without modifying OutBuf when !isFunction().
    size_t N = OutCap;
    char *P = Demangler.getFunctionBaseName(OutBuf, &N);
    if (!P)
      return {};
    OutBuf = P;
    if (N > OutCap)
      OutCap = N;
    while (N > 0 && (P[N - 1] == ' ' || P[N - 1] == '\0'))
      --N;
    return StringRef(P, N);
  }
};

static bool isPlainIdent(StringRef S) {
  if (S.empty())
    return false;
  auto IsStart = [](unsigned char C) {
    return (C >= 'A' && C <= 'Z') || (C >= 'a' && C <= 'z') || C == '_' ||
           C == '$';
  };
  auto IsCont = [&](unsigned char C) {
    return IsStart(C) || (C >= '0' && C <= '9');
  };
  if (!IsStart(static_cast<unsigned char>(S[0])))
    return false;
  for (size_t I = 1, E = S.size(); I < E; ++I)
    if (!IsCont(static_cast<unsigned char>(S[I])))
      return false;
  return true;
}

/// Identifiers that ItaniumDemangle can emit as a NameType or special
/// substitution without a matching "<len><ident>" source-name in the mangling.
static bool isReservedDemangledIdent(StringRef S) {
  return StringSwitch<bool>(S)
      .Cases({"std", "allocator", "basic_string", "string", "basic_istream",
              "istream", "basic_ostream", "ostream", "basic_iostream",
              "iostream", "void", "wchar_t", "bool", "char", "short", "int",
              "long", "float", "double", "__int128", "__float128", "decimal32",
              "decimal64", "decimal128", "half", "_Accum", "_Fract", "char8_t",
              "char16_t", "char32_t", "auto", "this", "nullptr", "throw",
              "noexcept", "operator"},
             true)
      .Default(false);
}

static inline uint16_t packTwoChar(char A, char B) {
  return static_cast<uint8_t>(A) |
         (static_cast<uint16_t>(static_cast<uint8_t>(B)) << 8);
}

/// Return a bitmask with bit (8*i + 7) set iff byte i of W is an ASCII digit.
/// Masking off the high bit first prevents carries across byte lanes.
static inline uint64_t asciiDigitMask(uint64_t W) {
  uint64_t Lo = W & 0x7f7f7f7f7f7f7f7fULL;
  uint64_t Ascii = ~W & 0x8080808080808080ULL;
  return (Lo + 0x5050505050505050ULL) & ~(Lo + 0x4646464646464646ULL) & Ascii;
}

/// Return true if S contains "cv" (conversion operator) or "v<0-9><1-9>"
/// (vendor-extended operator).
static bool hasConvOrVendorOp(StringRef S) {
  const char *Begin = S.data();
  const char *P = Begin;
  const char *End = Begin + S.size();
  while (P < End) {
    const char *V = static_cast<const char *>(std::memchr(P, 'v', End - P));
    if (!V)
      return false;
    if (V > Begin && V[-1] == 'c')
      return true;
    if (End - V >= 3 && V[1] >= '0' && V[1] <= '9' && V[2] >= '1' &&
        V[2] <= '9')
      return true;
    P = V + 1;
  }
  return false;
}

/// Return true if S contains an Itanium destructor code (D0/D1/D2/D4/D5) or a
/// literal '~' (for a source-name containing '~').
static bool hasDtorMarker(StringRef S) {
  const char *P = S.data();
  const char *End = P + S.size();
  while (End - P >= 2) {
    const char *D =
        static_cast<const char *>(std::memchr(P, 'D', (End - P) - 1));
    if (!D)
      break;
    char C = D[1];
    if (C == '0' || C == '1' || C == '2' || C == '4' || C == '5')
      return true;
    P = D + 1;
  }
  return std::memchr(S.data(), '~', S.size()) != nullptr;
}

/// Choose a heuristically rare byte offset in Needle for memchr-anchored
/// scanning of Itanium-mangled symbol tables.
static size_t pickAnchor(StringRef Needle) {
  auto Score = [](unsigned char C) -> int {
    if (C == 'q' || C == 'z' || C == 'x' || C == 'j' || C == 'Q' || C == 'Z' ||
        C == 'X' || C == 'J')
      return 0;
    if (C == 'k' || C == 'v' || C == 'w' || C == 'y' || C == 'K' || C == 'W' ||
        C == 'Y' || C == 'V')
      return 1;
    if (C >= 'A' && C <= 'Z' && C != 'E' && C != 'N' && C != 'I' && C != 'S' &&
        C != 'R' && C != 'K' && C != 'P')
      return 2;
    if (C >= '2' && C <= '9')
      return 3;
    return 10;
  };
  size_t Best = 0;
  int BestScore = 99;
  for (size_t I = 0, E = Needle.size(); I < E; ++I) {
    int Sc = Score(static_cast<unsigned char>(Needle[I]));
    if (Sc < BestScore) {
      BestScore = Sc;
      Best = I;
    }
  }
  return Best;
}

static bool containsSubstrAnchored(StringRef Hay, StringRef Needle) {
  if (Needle.empty())
    return true;
  if (Hay.size() < Needle.size())
    return false;
  size_t A = pickAnchor(Needle);
  char AC = Needle[A];
  const char *P = Hay.data() + A;
  const char *End = Hay.data() + Hay.size() - (Needle.size() - 1 - A);
  while (P < End) {
    const char *F = static_cast<const char *>(std::memchr(P, AC, End - P));
    if (!F)
      return false;
    if (std::memcmp(F - A, Needle.data(), Needle.size()) == 0)
      return true;
    P = F + 1;
  }
  return false;
}

struct OperatorCodeEntry {
  StringLiteral Name;
  const char *C1;
  const char *C2;
};

// All nameable operator spellings from ItaniumDemangle.h::Ops (excluding cv,
// which is handled as a conversion operator).
static constexpr OperatorCodeEntry NameableOps[] = {
    {"operator&=", "aN", nullptr},       {"operator=", "aS", nullptr},
    {"operator&&", "aa", nullptr},       {"operator&", "ad", "an"},
    {"operator co_await", "aw", nullptr}, {"operator()", "cl", "cp"},
    {"operator,", "cm", nullptr},        {"operator~", "co", nullptr},
    {"operator/=", "dV", nullptr},       {"operator delete[]", "da", nullptr},
    {"operator*", "de", "ml"},           {"operator delete", "dl", nullptr},
    {"operator/", "dv", nullptr},        {"operator^=", "eO", nullptr},
    {"operator^", "eo", nullptr},        {"operator==", "eq", nullptr},
    {"operator>=", "ge", nullptr},       {"operator>", "gt", nullptr},
    {"operator[]", "ix", nullptr},       {"operator<<=", "lS", nullptr},
    {"operator<=", "le", nullptr},       {"operator<<", "ls", nullptr},
    {"operator<", "lt", nullptr},        {"operator-=", "mI", nullptr},
    {"operator*=", "mL", nullptr},       {"operator-", "mi", "ng"},
    {"operator--", "mm", nullptr},       {"operator new[]", "na", nullptr},
    {"operator!=", "ne", nullptr},       {"operator!", "nt", nullptr},
    {"operator new", "nw", nullptr},     {"operator|=", "oR", nullptr},
    {"operator||", "oo", nullptr},       {"operator|", "or", nullptr},
    {"operator+=", "pL", nullptr},       {"operator+", "pl", "ps"},
    {"operator->*", "pm", nullptr},      {"operator++", "pp", nullptr},
    {"operator->", "pt", nullptr},       {"operator?", "qu", nullptr},
    {"operator%=", "rM", nullptr},       {"operator>>=", "rS", nullptr},
    {"operator%", "rm", nullptr},        {"operator>>", "rs", nullptr},
    {"operator<=>", "ss", nullptr},
};

/// Conservative (zero false-negative) pre-filter for matching Itanium-mangled
/// profile names against the active set of unique orphan basenames.
/// StringRef keys inserted into ActiveIdents must outlive the filter (they are
/// slices of OrphansByBaseName's owned StringMap keys).
class BaseNamePreFilter {
  static constexpr uint8_t WantPlain = 1;
  static constexpr uint8_t WantDtor = 2;
  static constexpr size_t AnchoredIdentLimit = 6;

  DenseMap<StringRef, uint8_t> ActiveIdents;
  SmallDenseMap<uint16_t, unsigned, 8> ActiveTwoChar;
  StringMap<unsigned> ActiveExtraNeedles;
  unsigned ConvOpCount = 0;
  unsigned UnfilterableCount = 0;
  size_t IdentsAtLastRebuild = 0;

  uint64_t FirstByLastDigit[10] = {};
  uint64_t PrefixBloom[64] = {};
  uint64_t LenMask = 0;
  uint64_t Bloom[32] = {};
  size_t MinLen = SIZE_MAX;
  size_t MaxLen = 0;
  SmallVector<uint16_t, 8> TwoCharList;

  static inline uint32_t prefixHash(uint8_t D, uint8_t C0, uint8_t C1) {
    uint32_t V = D | (static_cast<uint32_t>(C0) << 8) |
                 (static_cast<uint32_t>(C1) << 16);
    return (V * 2654435761u) >> 20;
  }

  static inline uint32_t identHash(size_t Len, const char *P) {
    uint32_t H = static_cast<uint32_t>(Len) * 2654435761u;
    H ^= static_cast<uint8_t>(P[0]) * 2246822519u;
    H ^= static_cast<uint8_t>(P[Len - 1]) * 3266489917u;
    H ^= static_cast<uint8_t>(P[Len >> 1]) * 668265263u;
    return H;
  }

  template <typename MapT, typename KeyT>
  static void adjustCount(MapT &M, const KeyT &K, int Delta) {
    if (Delta > 0) {
      M[K] += static_cast<unsigned>(Delta);
      return;
    }
    auto It = M.find(K);
    assert(It != M.end() && It->second >= static_cast<unsigned>(-Delta));
    if ((It->second -= static_cast<unsigned>(-Delta)) == 0)
      M.erase(It);
  }

  void adjustBaseName(StringRef B, int Delta) {
    StringRef Id = B;
    uint8_t IdBit = WantPlain;
    if (Id.consume_front("~"))
      IdBit = WantDtor;
    auto AdjustId = [&]() {
      if (Delta > 0) {
        ActiveIdents[Id] |= IdBit;
      } else {
        auto It = ActiveIdents.find(Id);
        assert(It != ActiveIdents.end());
        It->second &= ~IdBit;
        if (It->second == 0)
          ActiveIdents.erase(It);
      }
    };
    if (isPlainIdent(Id)) {
      if (!isReservedDemangledIdent(Id)) {
        AdjustId();
        return;
      }
      auto Add2 = [&](const char *C) {
        adjustCount(ActiveTwoChar, packTwoChar(C[0], C[1]), Delta);
      };
      if (Id == "std") {
        AdjustId();
        Add2("St");
      } else if (Id == "allocator") {
        AdjustId();
        Add2("Sa");
      } else if (Id == "basic_string") {
        AdjustId();
        Add2("Sb");
        Add2("Ss");
      } else if (Id == "string") {
        AdjustId();
        Add2("Ss");
      } else if (Id == "basic_istream" || Id == "istream") {
        AdjustId();
        Add2("Si");
      } else if (Id == "basic_ostream" || Id == "ostream") {
        AdjustId();
        Add2("So");
      } else if (Id == "basic_iostream" || Id == "iostream") {
        AdjustId();
        Add2("Sd");
      } else {
        UnfilterableCount += Delta;
      }
      return;
    }

    StringRef LitSuf = B;
    if (LitSuf.consume_front("operator\"\" ")) {
      if (isPlainIdent(LitSuf) && !LitSuf.starts_with("_GLOBAL__N")) {
        SmallString<64> Needle;
        raw_svector_ostream(Needle) << "li" << LitSuf.size() << LitSuf;
        adjustCount(ActiveExtraNeedles, Needle.str(), Delta);
      } else {
        adjustCount(ActiveTwoChar, packTwoChar('l', 'i'), Delta);
      }
      return;
    }

    if (B.starts_with("operator")) {
      for (const auto &Op : NameableOps) {
        if (Op.Name == B) {
          adjustCount(ActiveTwoChar, packTwoChar(Op.C1[0], Op.C1[1]), Delta);
          if (Op.C2)
            adjustCount(ActiveTwoChar, packTwoChar(Op.C2[0], Op.C2[1]), Delta);
          SmallString<32> Needle;
          raw_svector_ostream(Needle) << B.size() << B;
          adjustCount(ActiveExtraNeedles, Needle.str(), Delta);
          if (B.starts_with("operator "))
            ConvOpCount += Delta;
          return;
        }
      }
      if (B.starts_with("operator ")) {
        ConvOpCount += Delta;
        return;
      }
    }

    if (B == "~") {
      for (const char *C : {"D0", "D1", "D2", "D4", "D5", "1~"})
        adjustCount(ActiveTwoChar, packTwoChar(C[0], C[1]), Delta);
      return;
    }
    if (B == "(anonymous namespace)") {
      adjustCount(ActiveExtraNeedles, StringRef("_GLOBAL__N"), Delta);
      return;
    }
    UnfilterableCount += Delta;
  }

  void rebuildTwoChar() {
    TwoCharList.clear();
    TwoCharList.reserve(ActiveTwoChar.size());
    for (const auto &[Code, Cnt] : ActiveTwoChar) {
      (void)Cnt;
      TwoCharList.push_back(Code);
    }
  }

  void rebuildIdentMasks() {
    std::memset(FirstByLastDigit, 0, sizeof(FirstByLastDigit));
    std::memset(PrefixBloom, 0, sizeof(PrefixBloom));
    std::memset(Bloom, 0, sizeof(Bloom));
    LenMask = 0;
    MinLen = SIZE_MAX;
    MaxLen = 0;
    for (const auto &[Id, Mask] : ActiveIdents) {
      (void)Mask;
      size_t L = Id.size();
      MinLen = std::min(MinLen, L);
      MaxLen = std::max(MaxLen, L);
      LenMask |= 1ULL << (L & 63);
      uint8_t LD = static_cast<uint8_t>(L % 10);
      FirstByLastDigit[LD] |= 1ULL << (static_cast<uint8_t>(Id[0]) & 63);
      if (L >= 2) {
        uint32_t H = prefixHash(LD, static_cast<uint8_t>(Id[0]),
                                static_cast<uint8_t>(Id[1]));
        PrefixBloom[H >> 6] |= 1ULL << (H & 63);
      }
      uint32_t H = identHash(L, Id.data());
      Bloom[(H >> 6) & 31] |= 1ULL << (H & 63);
    }
    IdentsAtLastRebuild = ActiveIdents.size();
  }

  bool checkTransition(const char *Begin, const char *Q,
                       const char *End) const {
    uint8_t LD = static_cast<uint8_t>(Q[-1] - '0');
    uint8_t C0 = static_cast<uint8_t>(Q[0]);
    if (!(FirstByLastDigit[LD] & (1ULL << (C0 & 63))))
      return false;
    if (MinLen >= 2) {
      uint32_t H = prefixHash(LD, C0, static_cast<uint8_t>(Q[1]));
      if (!(PrefixBloom[H >> 6] & (1ULL << (H & 63))))
        return false;
    }
    // Check all suffixes of the digit run because a preceding source-name may
    // itself end in a digit (e.g., "_ZN4foo23barEv").
    size_t Len = 0, Mul = 1;
    const char *D = Q - 1;
    while (true) {
      unsigned Dig = static_cast<unsigned>(static_cast<uint8_t>(*D)) - '0';
      if (Dig >= 10)
        break;
      Len += Dig * Mul;
      if (Len > MaxLen)
        break;
      if (Dig != 0 && Len >= MinLen && static_cast<size_t>(End - Q) >= Len &&
          (LenMask & (1ULL << (Len & 63)))) {
        uint32_t H = identHash(Len, Q);
        if (Bloom[(H >> 6) & 31] & (1ULL << (H & 63))) {
          auto It = ActiveIdents.find(StringRef(Q, Len));
          if (It != ActiveIdents.end() &&
              ((It->second & WantPlain) ||
               hasDtorMarker(StringRef(Begin, End - Begin))))
            return true;
        }
      }
      if (D == Begin)
        break;
      Mul *= 10;
      if (Mul > MaxLen)
        break;
      --D;
    }
    return false;
  }

  bool mayMatchIdent(StringRef S) const {
    if (ActiveIdents.empty() || S.size() < MinLen + 1)
      return false;
    const char *Buf = S.data();
    const char *P = Buf;
    const char *End = Buf + S.size();
    const char *Limit = End - MinLen;
    while (P + 8 <= Limit) {
      uint64_t W0 = support::endian::read64le(P);
      uint64_t DM0 = asciiDigitMask(W0);
      if (DM0) {
        uint64_t W1 = support::endian::read64le(P + 1);
        uint64_t Tr = DM0 & ~asciiDigitMask(W1);
        while (Tr) {
          unsigned Bit = llvm::countr_zero(Tr);
          if (checkTransition(Buf, P + (Bit >> 3) + 1, End))
            return true;
          Tr &= Tr - 1;
        }
      }
      P += 8;
    }
    while (P < Limit) {
      if (static_cast<unsigned>(static_cast<uint8_t>(P[0])) - '0' < 10 &&
          static_cast<unsigned>(static_cast<uint8_t>(P[1])) - '0' >= 10 &&
          checkTransition(Buf, P + 1, End))
        return true;
      ++P;
    }
    return false;
  }

  bool mayMatchTwoChar(StringRef S) const {
    if (TwoCharList.empty() || S.size() < 2)
      return false;
    for (uint16_t Code : TwoCharList) {
      char C0 = static_cast<char>(Code & 0xff);
      char C1 = static_cast<char>(Code >> 8);
      const char *P = S.data();
      const char *End = P + S.size() - 1;
      while (P < End) {
        const char *F = static_cast<const char *>(std::memchr(P, C0, End - P));
        if (!F)
          break;
        if (F[1] == C1)
          return true;
        P = F + 1;
      }
    }
    return false;
  }

public:
  void add(StringRef B) { adjustBaseName(B, +1); }

  void finalize() {
    rebuildIdentMasks();
    rebuildTwoChar();
  }

  void remove(StringRef B) {
    size_t PrevTC = ActiveTwoChar.size();
    adjustBaseName(B, -1);
    if (ActiveTwoChar.size() != PrevTC)
      rebuildTwoChar();
    if (!ActiveIdents.empty() &&
        (ActiveIdents.size() * 2 <= IdentsAtLastRebuild ||
         (ActiveIdents.size() <= AnchoredIdentLimit &&
          IdentsAtLastRebuild > AnchoredIdentLimit)))
      rebuildIdentMasks();
  }

  bool empty() const {
    return UnfilterableCount == 0 && ConvOpCount == 0 && ActiveIdents.empty() &&
           ActiveTwoChar.empty() && ActiveExtraNeedles.empty();
  }

  bool isPureSmallIdents() const {
    return UnfilterableCount == 0 && ConvOpCount == 0 &&
           ActiveTwoChar.empty() && ActiveExtraNeedles.empty() &&
           !ActiveIdents.empty() && ActiveIdents.size() <= AnchoredIdentLimit;
  }

  const DenseMap<StringRef, uint8_t> &getActiveIdents() const {
    return ActiveIdents;
  }

  bool mayMatch(StringRef S) const {
    if (!DemangledBaseNameHelper::mayBeMangledFunction(S))
      return false;
    if (UnfilterableCount > 0)
      return true;
    // Trailing-space trimming in DemangledBaseNameHelper::get can shorten a
    // source-name containing ' ', so handle such names conservatively.
    if (std::memchr(S.data(), ' ', S.size()) != nullptr)
      return true;
    if (ConvOpCount > 0 && hasConvOrVendorOp(S))
      return true;
    if (mayMatchTwoChar(S))
      return true;
    for (const auto &Entry : ActiveExtraNeedles)
      if (containsSubstrAnchored(S, Entry.getKey()))
        return true;
    return mayMatchIdent(S);
  }
};

} // namespace

// Demangle \p FName and return the base function name (stripping namespaces,
// templates, and parameter types). Returns an empty string on failure.
static std::string getDemangledBaseName(ItaniumPartialDemangler &Demangler,
                                        StringRef FName) {
  if (!DemangledBaseNameHelper::mayBeMangledFunction(FName))
    return std::string();
  SmallString<256> FunctionName(FName);
  if (Demangler.partialDemangle(FunctionName.c_str()))
    return std::string();
  size_t BaseNameSize = 0;
  // The demangler API follows the __cxa_demangle one, and thus needs a
  // pointer that originates from malloc (or nullptr) and the caller is
  // responsible for free()-ing the buffer.
  char *BaseNamePtr = Demangler.getFunctionBaseName(nullptr, &BaseNameSize);
  std::string Result = (BaseNamePtr && BaseNameSize)
                           ? std::string(BaseNamePtr, BaseNameSize)
                           : std::string();
  free(BaseNamePtr);
  // Trim trailing whitespace/null — getFunctionBaseName may include trailing
  // characters in the reported size.
  while (!Result.empty() && (Result.back() == ' ' || Result.back() == '\0'))
    Result.pop_back();
  return Result;
}

void SampleProfileMatcher::matchFunctionsWithoutProfileByBasename() {
  if (FunctionsWithoutProfile.empty() ||
      !Opts.load_func_profile_for_cg_matching)
    return;
  auto NameTable = Reader.getNameTable();
  if (NameTable.empty())
    return;

  DemangledBaseNameHelper Demangler;

  // Build a map from demangled basename to orphan function. Only keep
  // basenames that map to exactly one orphan — ambiguous basenames like
  // "get" or "operator()" would produce false positives.
  StringMap<Function *> OrphansByBaseName;
  StringSet<> AmbiguousBaseNames;
  for (auto &[FuncId, Func] : FunctionsWithoutProfile) {
    StringRef BaseName = Demangler.get(Func->getName());
    if (BaseName.empty() || AmbiguousBaseNames.count(BaseName))
      continue;
    auto [It, Inserted] = OrphansByBaseName.try_emplace(BaseName, Func);
    if (!Inserted) {
      // More than one orphan shares this basename — mark ambiguous.
      OrphansByBaseName.erase(It);
      AmbiguousBaseNames.insert(BaseName);
    }
  }
  if (OrphansByBaseName.empty())
    return;

  ArrayRef<FunctionId> NameEntries = Reader.getNameTableEntries();
  StringRef RawBuf = Reader.getNameTableBuffer();
  const bool NamesNullTerminated = !RawBuf.empty();

  // Probe a small window around each orphan's mangled name in the (typically
  // sorted) name table to retire already-ambiguous basenames (such as common
  // template instantiations, constructors, and destructors) before scanning.
  // This is sound even when NameEntries is unsorted because we only retire a
  // basename after observing two distinct indices with that exact basename, and
  // we never insert into CandidateByBaseName here so its order stays unchanged.
  if (NameEntries.size() > 64) {
    constexpr size_t ProbeRadius = 32;
    for (const auto &Entry : OrphansByBaseName) {
      StringRef BaseName = Entry.getKey();
      StringRef Key = Entry.getValue()->getName();
      if (Key.empty())
        continue;
      size_t Lo = 0, Hi = NameEntries.size();
      while (Lo < Hi) {
        size_t Mid = Lo + (Hi - Lo) / 2;
        if (NameEntries[Mid].stringRef() < Key)
          Lo = Mid + 1;
        else
          Hi = Mid;
      }
      StringRef PlainId = BaseName;
      PlainId.consume_front("~");
      SmallString<64> Needle;
      if (isPlainIdent(PlainId) && !isReservedDemangledIdent(PlainId))
        raw_svector_ostream(Needle) << PlainId.size() << PlainId;

      unsigned Seen = 0;
      auto CheckIdx = [&](size_t Idx) -> bool {
        StringRef S = NameEntries[Idx].stringRef();
        if (S.empty())
          return false;
        if (!Needle.empty() && !containsSubstrAnchored(S, Needle))
          return false;
        if (Demangler.get(S, NamesNullTerminated) == BaseName && ++Seen == 2) {
          AmbiguousBaseNames.insert(BaseName);
          return true;
        }
        return false;
      };
      for (size_t D = 0; D < ProbeRadius; ++D) {
        if (Lo + D < NameEntries.size() && CheckIdx(Lo + D))
          break;
        if (D < Lo && CheckIdx(Lo - 1 - D))
          break;
      }
    }
  }

  BaseNamePreFilter Filter;
  for (const auto &Entry : OrphansByBaseName)
    if (!AmbiguousBaseNames.count(Entry.getKey()))
      Filter.add(Entry.getKey());
  if (Filter.empty())
    return;
  Filter.finalize();

  // Scan the profile NameTable for candidates whose demangled basename matches
  // a unique orphan. Use a map to track exactly one candidate per basename.
  MapVector<std::string, FunctionId, StringMap<unsigned>> CandidateByBaseName;

  auto RecordMatch = [&](StringRef ProfBaseName, FunctionId ProfileFuncId) {
    if (!OrphansByBaseName.count(ProfBaseName) ||
        AmbiguousBaseNames.count(ProfBaseName))
      return;
    if (!CandidateByBaseName.try_emplace(ProfBaseName.str(), ProfileFuncId)
             .second) {
      // More than one profile entry shares this basename — mark ambiguous.
      AmbiguousBaseNames.insert(ProfBaseName);
      Filter.remove(ProfBaseName);
    }
  };

  // Fast path for a small set of pure plain-identifier orphans: scan the
  // contiguous NUL-terminated string buffer with memchr-anchored searches for
  // each "<len><ident>" needle, stopping each needle once all orphans sharing
  // that identifier are ambiguous. Newly discovered unique candidates are
  // sorted by buffer offset to preserve exact NameTable insertion order.
  auto RunAnchored = [&](StringRef RemBuf) {
    const char *BufBegin = RemBuf.data();
    const char *BufEnd = BufBegin + RemBuf.size();
    SmallVector<std::pair<std::string, StringRef>, 8> Pending;
    StringMap<StringRef> PendingMap;

    auto RecordAnchored = [&](StringRef BaseName, StringRef ProfName) {
      if (AmbiguousBaseNames.count(BaseName))
        return;
      auto Existing = CandidateByBaseName.find(BaseName.str());
      if (Existing != CandidateByBaseName.end()) {
        if (Existing->second.stringRef().data() != ProfName.data())
          AmbiguousBaseNames.insert(BaseName);
        return;
      }
      auto [It, Inserted] = PendingMap.try_emplace(BaseName, ProfName);
      if (Inserted) {
        Pending.emplace_back(BaseName.str(), ProfName);
      } else if (It->second.data() != ProfName.data()) {
        AmbiguousBaseNames.insert(BaseName);
      }
    };

    SmallVector<StringRef, 8> Ids;
    Ids.reserve(Filter.getActiveIdents().size());
    for (const auto &[Id, Mask] : Filter.getActiveIdents()) {
      (void)Mask;
      Ids.push_back(Id);
    }

    for (StringRef Id : Ids) {
      SmallString<64> DtorBuf;
      DtorBuf.push_back('~');
      DtorBuf.append(Id);
      StringRef Dtor = DtorBuf;
      bool WantPlain =
          OrphansByBaseName.count(Id) && !AmbiguousBaseNames.count(Id);
      bool WantDtor =
          OrphansByBaseName.count(Dtor) && !AmbiguousBaseNames.count(Dtor);
      if (!WantPlain && !WantDtor)
        continue;

      SmallString<64> Needle;
      raw_svector_ostream(Needle) << Id.size() << Id;
      if (RemBuf.size() < Needle.size())
        continue;

      size_t A = pickAnchor(Needle);
      char AC = Needle[A];
      const char *P = BufBegin + A;
      const char *SearchEnd = BufEnd - (Needle.size() - 1 - A);
      while (P < SearchEnd) {
        const char *F =
            static_cast<const char *>(std::memchr(P, AC, SearchEnd - P));
        if (!F)
          break;
        const char *Hit = F - A;
        if (std::memcmp(Hit, Needle.data(), Needle.size()) == 0) {
          const char *S = Hit;
          while (S > BufBegin && S[-1] != '\0')
            --S;
          const char *E = static_cast<const char *>(std::memchr(
              Hit + Needle.size(), '\0', BufEnd - (Hit + Needle.size())));
          assert(E && "NameTable raw buffer must be NUL-terminated");
          StringRef ProfName(S, static_cast<size_t>(E - S));
          if (WantPlain || hasDtorMarker(ProfName)) {
            StringRef PB = Demangler.get(ProfName, /*IsNullTerminated=*/true);
            // Only count matches for this needle's Id / ~Id so a symbol
            // containing two active identifiers is never double-counted.
            if (WantPlain && PB == Id) {
              RecordAnchored(Id, ProfName);
              WantPlain = !AmbiguousBaseNames.count(Id);
            } else if (WantDtor && PB == Dtor) {
              RecordAnchored(Dtor, ProfName);
              WantDtor = !AmbiguousBaseNames.count(Dtor);
            }
            if (!WantPlain && !WantDtor)
              break;
          }
          if (static_cast<size_t>(BufEnd - (E + 1)) < Needle.size())
            break;
          P = E + 1 + A;
          continue;
        }
        P = F + 1;
      }
    }

    // If any orphan remains non-ambiguous, also inspect any strings containing
    // a space (trailing-space trimming can change a source-name's length).
    bool AnyUnresolved = false;
    for (StringRef Id : Ids) {
      SmallString<64> DtorBuf;
      DtorBuf.push_back('~');
      DtorBuf.append(Id);
      if ((OrphansByBaseName.count(Id) && !AmbiguousBaseNames.count(Id)) ||
          (OrphansByBaseName.count(DtorBuf) &&
           !AmbiguousBaseNames.count(DtorBuf))) {
        AnyUnresolved = true;
        break;
      }
    }
    if (AnyUnresolved) {
      const char *P = BufBegin;
      while (P < BufEnd) {
        const char *Sp =
            static_cast<const char *>(std::memchr(P, ' ', BufEnd - P));
        if (!Sp)
          break;
        const char *S = Sp;
        while (S > BufBegin && S[-1] != '\0')
          --S;
        const char *E = static_cast<const char *>(
            std::memchr(Sp + 1, '\0', BufEnd - (Sp + 1)));
        assert(E && "NameTable raw buffer must be NUL-terminated");
        StringRef ProfName(S, static_cast<size_t>(E - S));
        StringRef PB = Demangler.get(ProfName, /*IsNullTerminated=*/true);
        if (!PB.empty() && OrphansByBaseName.count(PB))
          RecordAnchored(PB, ProfName);
        P = E + 1;
      }
    }

    llvm::sort(Pending, [](const auto &L, const auto &R) {
      return L.second.data() < R.second.data();
    });
    for (auto &[BaseName, ProfName] : Pending)
      if (!AmbiguousBaseNames.count(BaseName))
        CandidateByBaseName.try_emplace(std::move(BaseName),
                                        FunctionId(ProfName));
  };

  auto ScanRange = [&](auto &&Range) {
    for (FunctionId ProfileFuncId : Range) {
      if (Filter.empty())
        break;
      StringRef ProfName = ProfileFuncId.stringRef();
      if (ProfName.empty())
        continue;
      if (!RawBuf.empty() && Filter.isPureSmallIdents()) {
        size_t Off = static_cast<size_t>(ProfName.data() - RawBuf.data());
        RunAnchored(RawBuf.drop_front(Off));
        break;
      }
      if (!Filter.mayMatch(ProfName))
        continue;
      StringRef ProfBaseName = Demangler.get(ProfName, NamesNullTerminated);
      if (!ProfBaseName.empty())
        RecordMatch(ProfBaseName, ProfileFuncId);
    }
  };

  if (!RawBuf.empty() && Filter.isPureSmallIdents())
    RunAnchored(RawBuf);
  else if (!NameEntries.empty())
    ScanRange(NameEntries);
  else
    ScanRange(NameTable);

  CandidateByBaseName.remove_if([&](const auto &Entry) {
    return AmbiguousBaseNames.count(Entry.first) != 0;
  });

  if (CandidateByBaseName.empty())
    return;

  if (Reader.hasDeferredDeclarations())
    flushDeferredDeclarations();

  // Load candidate profiles on demand, match, and flatten.
  DenseSet<StringRef> ToLoad;
  for (auto &[BaseName, ProfId] : CandidateByBaseName)
    ToLoad.insert(ProfId.stringRef());
  Reader.read(ToLoad);

  unsigned MatchCount = 0;
  SampleProfileMap NewlyLoadedProfiles;
  for (auto &[BaseName, ProfId] : CandidateByBaseName) {
    if (!isProfileUnused(ProfId))
      continue;
    Function *OrphanFunc = OrphansByBaseName.lookup(BaseName);
    if (!OrphanFunc)
      continue;

    FuncToProfileNameMap[OrphanFunc] = ProfId;
    MatchedAnchorCache[ProfId] = OrphanFunc;
    if (const auto *FS = Reader.getSamplesFor(ProfId.stringRef()))
      NewlyLoadedProfiles.create(FS->getFunction()).merge(*FS);
    MatchCount++;
    LLVM_DEBUG(dbgs() << "Direct basename match: " << OrphanFunc->getName()
                      << " (IR) -> " << ProfId << " (Profile)"
                      << " [basename: " << BaseName << "]\n");
  }

  // Flatten newly loaded profiles so inlined callees are available for
  // subsequent LCS-based CG matching.
  if (!NewlyLoadedProfiles.empty())
    ProfileConverter::flattenProfile(NewlyLoadedProfiles, FlattenedProfiles,
                                     FunctionSamples::ProfileIsCS);

  NumDirectProfileMatch += MatchCount;
  LLVM_DEBUG(dbgs() << "Direct basename matching found " << MatchCount
                    << " matches\n");
}

bool SampleProfileMatcher::functionMatchesProfileHelper(
    const Function &IRFunc, const FunctionId &ProfFunc) {
  // The value is in the range [0, 1]. The bigger the value is, the more similar
  // two sequences are.
  float Similarity = 0.0;

  // Match the functions if they have the same base name(after demangling) and
  // skip the similarity check.
  ItaniumPartialDemangler Demangler;
  auto IRBaseName = getDemangledBaseName(Demangler, IRFunc.getName());
  auto ProfBaseName = getDemangledBaseName(Demangler, ProfFunc.stringRef());
  if (!IRBaseName.empty() && IRBaseName == ProfBaseName) {
    LLVM_DEBUG(dbgs() << "The functions " << IRFunc.getName() << "(IR) and "
                      << ProfFunc << "(Profile) share the same base name: "
                      << IRBaseName << ".\n");
    return true;
  }

  const auto *FSForMatching = getFlattenedSamplesFor(ProfFunc);
  // With extbinary profile format, initial profile loading only reads profile
  // based on current function names in the module.
  // However, if a function is renamed, sample loader skips to load its original
  // profile(which has a different name), we will miss this case. To address
  // this, we load the top-level profile candidate explicitly for the matching.
  if (!FSForMatching && Opts.load_func_profile_for_cg_matching) {
    DenseSet<StringRef> TopLevelFunc({ProfFunc.stringRef()});
    if (std::error_code EC = Reader.read(TopLevelFunc))
      return false;
    FSForMatching = Reader.getSamplesFor(ProfFunc.stringRef());
    // Flatten the newly loaded profile so its inlined callees get their own
    // entries in FlattenedProfiles, making them discoverable by subsequent
    // CG matching steps.
    if (FSForMatching) {
      SampleProfileMap TempProfiles;
      TempProfiles.create(FSForMatching->getFunction()).merge(*FSForMatching);
      ProfileConverter::flattenProfile(TempProfiles, FlattenedProfiles,
                                       FunctionSamples::ProfileIsCS);
      FSForMatching = getFlattenedSamplesFor(ProfFunc);
    }
    LLVM_DEBUG({
      if (FSForMatching)
        dbgs() << "Read top-level function " << ProfFunc
               << " for call-graph matching\n";
    });
  }
  if (!FSForMatching)
    return false;
  // The check for similarity or checksum may not be reliable if the function is
  // tiny, we use the number of basic block as a proxy for the function
  // complexity and skip the matching if it's too small.
  if (IRFunc.size() < Opts.min_func_count_for_cg_matching ||
      FSForMatching->getBodySamples().size() <
          Opts.min_func_count_for_cg_matching)
    return false;

  // For probe-based function, we first trust the checksum info. If the checksum
  // doesn't match, we continue checking for similarity.
  if (FunctionSamples::ProfileIsProbeBased) {
    const auto *FuncDesc = ProbeManager->getDesc(IRFunc);
    if (FuncDesc &&
        !ProbeManager->profileIsHashMismatched(*FuncDesc, *FSForMatching)) {
      LLVM_DEBUG(dbgs() << "The checksums for " << IRFunc.getName()
                        << "(IR) and " << ProfFunc << "(Profile) match.\n");

      return true;
    }
  }

  AnchorMap IRAnchors;
  findIRAnchors(IRFunc, IRAnchors);
  AnchorMap ProfileAnchors;
  findProfileAnchors(*FSForMatching, ProfileAnchors);

  AnchorList FilteredIRAnchorsList;
  AnchorList FilteredProfileAnchorList;
  getFilteredAnchorList(IRAnchors, ProfileAnchors, FilteredIRAnchorsList,
                        FilteredProfileAnchorList);

  // Similarly skip the matching if the num of anchors is not enough.
  if (FilteredIRAnchorsList.size() < Opts.min_call_count_for_cg_matching ||
      FilteredProfileAnchorList.size() < Opts.min_call_count_for_cg_matching)
    return false;

  // Use the diff algorithm to find the LCS between IR and profile.

  // Don't recursively match the callee function to avoid infinite matching,
  // callee functions will be handled later since it's processed in top-down
  // order .
  LocToLocMap MatchedAnchors =
      longestCommonSequence(FilteredIRAnchorsList, FilteredProfileAnchorList,
                            false /* Match unused functions */);

  Similarity = static_cast<float>(MatchedAnchors.size()) /
               FilteredProfileAnchorList.size();

  LLVM_DEBUG(dbgs() << "The similarity between " << IRFunc.getName()
                    << "(IR) and " << ProfFunc << "(profile) is "
                    << format("%.2f", Similarity) << "\n");
  assert((Similarity >= 0 && Similarity <= 1.0) &&
         "Similarity value should be in [0, 1]");
  return Similarity * 100 > Opts.func_profile_similarity_threshold;
}

// If FindMatchedProfileOnly is set to true, only use the processed function
// results. This is used for skipping the repeated recursive matching.
bool SampleProfileMatcher::functionMatchesProfile(Function &IRFunc,
                                                  const FunctionId &ProfFunc,
                                                  bool FindMatchedProfileOnly) {
  auto R = FuncProfileMatchCache.find({&IRFunc, ProfFunc});
  if (R != FuncProfileMatchCache.end())
    return R->second;

  if (FindMatchedProfileOnly)
    return false;

  bool Matched = functionMatchesProfileHelper(IRFunc, ProfFunc);
  FuncProfileMatchCache[{&IRFunc, ProfFunc}] = Matched;
  if (Matched) {
    FuncToProfileNameMap[&IRFunc] = ProfFunc;
    LLVM_DEBUG(dbgs() << "Function:" << IRFunc.getName()
                      << " matches profile:" << ProfFunc << "\n");
  }

  return Matched;
}

void SampleProfileMatcher::UpdateWithSalvagedProfiles() {
  DenseSet<StringRef> ProfileSalvagedFuncs;
  // Update FuncNameToProfNameMap and SymbolMap.
  for (auto &I : FuncToProfileNameMap) {
    assert(I.first && "New function is null");
    FunctionId FuncName(I.first->getName());
    ProfileSalvagedFuncs.insert(I.second.stringRef());
    FuncNameToProfNameMap->emplace(FuncName, I.second);

    // We need to remove the old entry to avoid duplicating the function
    // processing.
    SymbolMap->erase(FuncName);
    [[maybe_unused]] auto Ret = SymbolMap->emplace(I.second, I.first);
    LLVM_DEBUG({
      if (!Ret.second)
        dbgs() << "Profile Function " << I.second
               << " has already been matched to another IR function.\n";
    });
  }

  // With extbinary profile format, initial profile loading only reads profile
  // based on current function names in the module, so we need to load top-level
  // profiles for functions with different profile name explicitly after
  // function-profile name map is established with stale profile matching.
  Reader.read(ProfileSalvagedFuncs);
  Reader.setFuncNameToProfNameMap(*FuncNameToProfNameMap);
}

void SampleProfileMatcher::flushDeferredDeclarations() {
  if (!Reader.hasDeferredDeclarations())
    return;
  if (FlushDeferredProfiles)
    FlushDeferredProfiles();
  else
    (void)Reader.loadDeferredDeclarations();
  ProfileConverter::flattenProfile(Reader.getProfiles(), FlattenedProfiles,
                                   FunctionSamples::ProfileIsCS);
}

void SampleProfileMatcher::runOnModule() {
  ProfileConverter::flattenProfile(Reader.getProfiles(), FlattenedProfiles,
                                   FunctionSamples::ProfileIsCS);
  // Disable SalvageUnusedProfile if the module has an extremely large number of
  // functions to limit compile time.
  SalvageUnusedProfile = SalvageUnusedProfile &&
                         M.size() < Opts.salvage_unused_profile_max_functions;

  if (SalvageUnusedProfile) {
    findFunctionsWithoutProfile();
    matchFunctionsWithoutProfileByBasename();
  }

  // If declaration profiles are still deferred, no defined function has a
  // top-level profile and no basename candidate was found. Declaration profiles
  // can only affect output via call-graph matching from a defined function
  // appearing as an inlinee (hence in NameTable) that has an IR anchor in
  // FunctionsWithoutProfile.
  if (Reader.hasDeferredDeclarations() && SalvageStaleProfile &&
      SalvageUnusedProfile && !FunctionsWithoutProfile.empty()) {
    for (Function &F : M) {
      if (skipProfileForFunction(F))
        continue;
      if (!Reader.contains(FunctionSamples::getCanonicalFnName(F)))
        continue;
      AnchorMap IRAnchors;
      findIRAnchors(F, IRAnchors);
      if (llvm::any_of(IRAnchors, [&](const auto &IR) {
            return FunctionsWithoutProfile.count(IR.second) != 0;
          })) {
        flushDeferredDeclarations();
        break;
      }
    }
  }

  // Process the matching in top-down order so that the caller matching result
  // can be used to the callee matching.
  if (!FlattenedProfiles.empty() || !FuncToProfileNameMap.empty()) {
    std::vector<Function *> TopDownFunctionList;
    TopDownFunctionList.reserve(M.size());
    buildTopDownFuncOrder(CG, TopDownFunctionList);
    for (auto *F : TopDownFunctionList) {
      if (skipProfileForFunction(*F))
        continue;
      runOnFunction(*F);
    }
  }

  if (SalvageUnusedProfile)
    UpdateWithSalvagedProfiles();

  if (SalvageStaleProfile)
    distributeIRToProfileLocationMap();

  computeAndReportProfileStaleness();
}

void SampleProfileMatcher::distributeIRToProfileLocationMap(
    FunctionSamples &FS) {
  const auto ProfileMappings = FuncMappings.find(FS.getFuncName());
  if (ProfileMappings != FuncMappings.end()) {
    FS.setIRToProfileLocationMap(&(ProfileMappings->second));
  }

  for (auto &Callees :
       const_cast<CallsiteSampleMap &>(FS.getCallsiteSamples())) {
    for (auto &FS : Callees.second) {
      distributeIRToProfileLocationMap(FS.second);
    }
  }
}

// Use a central place to distribute the matching results. Outlined and inlined
// profile with the function name will be set to the same pointer.
void SampleProfileMatcher::distributeIRToProfileLocationMap() {
  if (FuncMappings.empty())
    return;
  for (auto &I : Reader.getProfiles()) {
    distributeIRToProfileLocationMap(I.second);
  }
}
