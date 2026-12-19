//===- Transforms/IPO/SampleProfileMatcher.h ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// This file provides the interface for SampleProfileMatcher.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_IPO_SAMPLEPROFILEMATCHER_H
#define LLVM_TRANSFORMS_IPO_SAMPLEPROFILEMATCHER_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Transforms/Utils/SampleProfileLoaderBaseImpl.h"

namespace llvm {

struct IPOOptions;

using AnchorList = std::vector<std::pair<LineLocation, FunctionId>>;
using AnchorMap = std::map<LineLocation, FunctionId>;

// Sample profile matching - fuzzy match.
class SampleProfileMatcher {
  const IPOOptions &Opts;
  // -salvage-stale-profile and -salvage-unused-profile, resolved by the loader.
  bool SalvageStaleProfile;
  bool SalvageUnusedProfile;
  Module &M;
  SampleProfileReader &Reader;
  LazyCallGraph &CG;
  const PseudoProbeManager *ProbeManager;
  const ThinOrFullLTOPhase LTOPhase;
  SampleProfileMap FlattenedProfiles;
  // For each function, the matcher generates a map, of which each entry is a
  // mapping from the source location of current build to the source location
  // in the profile.
  StringMap<LocToLocMap> FuncMappings;
  // Hash mapping cache for matched anchor pairs in stale profile matching
  DenseMap<FunctionId, const Function *> MatchedAnchorCache;

  // Match state for an anchor/callsite.
  enum class MatchState {
    Unknown = 0,
    // Initial match between input profile and current IR.
    InitialMatch = 1,
    // Initial mismatch between input profile and current IR.
    InitialMismatch = 2,
    // InitialMatch stays matched after fuzzy profile matching.
    UnchangedMatch = 3,
    // InitialMismatch stays mismatched after fuzzy profile matching.
    UnchangedMismatch = 4,
    // InitialMismatch is recovered after fuzzy profile matching.
    RecoveredMismatch = 5,
    // InitialMatch is removed and becomes mismatched after fuzzy profile
    // matching.
    RemovedMatch = 6,
  };

  // For each function, store every callsite and its matching state into this
  // map, of which each entry is a pair of callsite location and MatchState.
  // This is used for profile staleness computation and report.
  StringMap<DenseMap<LineLocation, MatchState>> FuncCallsiteMatchStates;

  // A map from a pair of function and profile name to a boolean value
  // indicating whether they are matched. This is used as a cache for the
  // matching result.
  DenseMap<std::pair<const Function *, FunctionId>, bool> FuncProfileMatchCache;
  // The new functions found by the call graph matching. The map's key is the
  // the new(renamed) function pointer and the value is old(unused) profile
  // name.
  MapVector<Function *, FunctionId> FuncToProfileNameMap;

  // The names of new callees that have no function in the module (inlined and
  // removed before the post-link matching) matched to unused profiles at the
  // callsites of the functions' profiles, by their demangled base names. The
  // key is the callee name in the IR's inlined code and the value is the old
  // (unused) profile name.
  DenseMap<FunctionId, FunctionId> InlinedFuncToProfileNameMap;

  // Demangled base names by mangled name.
  StringMap<std::string> BaseNameCache;

  // A map pointer to the FuncNameToProfNameMap in SampleProfileLoader,
  // which maps the function name to the matched profile name. This is used
  // for sample loader to look up profile using the new name.
  HashKeyMap<DenseMap, FunctionId, FunctionId> *FuncNameToProfNameMap;

  // A map pointer to the SymbolMap in SampleProfileLoader, which stores all
  // the original matched symbols before the matching. this is to determine if
  // the profile is unused(to be matched) or not.
  HashKeyMap<DenseMap, FunctionId, Function *> *SymbolMap;

  // The new functions from IR.
  HashKeyMap<DenseMap, FunctionId, Function *> FunctionsWithoutProfile;

  // Pointer to the Profile Symbol List in the reader.
  std::shared_ptr<ProfileSymbolList> PSL;

  // Profile mismatch statstics:
  uint64_t TotalProfiledFunc = 0;
  // Num of checksum-mismatched function.
  uint64_t NumStaleProfileFunc = 0;
  uint64_t TotalProfiledCallsites = 0;
  uint64_t NumMismatchedCallsites = 0;
  uint64_t NumRecoveredCallsites = 0;
  // Total samples for all profiled functions.
  uint64_t TotalFunctionSamples = 0;
  // Total samples for all checksum-mismatched functions.
  uint64_t MismatchedFunctionSamples = 0;
  uint64_t MismatchedCallsiteSamples = 0;
  uint64_t RecoveredCallsiteSamples = 0;

  // Profile call-graph matching statstics:
  uint64_t NumCallGraphRecoveredProfiledFunc = 0;
  uint64_t NumCallGraphRecoveredFuncSamples = 0;

  // A dummy name for unknown indirect callee, used to differentiate from a
  // non-call instruction that also has an empty callee name.
  static constexpr const char *UnknownIndirectCallee =
      "unknown.indirect.callee";

public:
  SampleProfileMatcher(
      const IPOOptions &Opts, Module &M, SampleProfileReader &Reader,
      LazyCallGraph &CG, const PseudoProbeManager *ProbeManager,
      ThinOrFullLTOPhase LTOPhase,
      HashKeyMap<DenseMap, FunctionId, Function *> &SymMap,
      std::shared_ptr<ProfileSymbolList> PSL,
      HashKeyMap<DenseMap, FunctionId, FunctionId> &FuncNameToProfNameMap,
      bool SalvageStaleProfile, bool SalvageUnusedProfile)
      : Opts(Opts), SalvageStaleProfile(SalvageStaleProfile),
        SalvageUnusedProfile(SalvageUnusedProfile), M(M), Reader(Reader),
        CG(CG), ProbeManager(ProbeManager), LTOPhase(LTOPhase),
        FuncNameToProfNameMap(&FuncNameToProfNameMap), SymbolMap(&SymMap),
        PSL(PSL) {};
  LLVM_ABI void runOnModule();
  void clearMatchingData() {
    // Do not clear FuncMappings, it stores IRLoc to ProfLoc remappings which
    // will be used for sample loader.
    // Do not clear FlattenedProfiles as it contains function names referenced
    // by FuncNameToProfNameMap. Clearing this memory could lead to a
    // use-after-free error.
    freeContainer(FuncCallsiteMatchStates);
    freeContainer(FunctionsWithoutProfile);
    freeContainer(FuncToProfileNameMap);
    freeContainer(InlinedFuncToProfileNameMap);
    freeContainer(BaseNameCache);
  }

private:
  FunctionSamples *getFlattenedSamplesFor(const FunctionId &Fname) {
    auto It = FlattenedProfiles.find(Fname);
    if (It != FlattenedProfiles.end())
      return &It->second;
    return nullptr;
  }
  FunctionSamples *getFlattenedSamplesFor(const Function &F) {
    StringRef CanonFName = FunctionSamples::getCanonicalFnName(F);
    return getFlattenedSamplesFor(FunctionId(CanonFName));
  }
  template <typename T> inline void freeContainer(T &C) {
    T Empty;
    std::swap(C, Empty);
  }
  void getFilteredAnchorList(const AnchorMap &IRAnchors,
                             const AnchorMap &ProfileAnchors,
                             AnchorList &FilteredIRAnchorsList,
                             AnchorList &FilteredProfileAnchorList);
  void runOnFunction(Function &F);
  // Record the callsite match states (under \p StatesKey) and run the matching
  // of the function \p FuncName, with the IR anchors \p IRAnchors, to its
  // profile \p FS.
  void runMatchingWithAnchors(StringRef FuncName, StringRef StatesKey,
                              const FunctionSamples &FS,
                              const AnchorMap &IRAnchors,
                              bool ChecksumMismatch);
  // Run the matching for the functions that have no function in the module,
  // only inlined code (after the pre-link), with the IR anchors of their
  // inlined code.
  void runOnInlinedFunctions();
  void findIRAnchors(const Function &F, AnchorMap &IRAnchors) const;
  void findProfileAnchors(const FunctionSamples &FS,
                          AnchorMap &ProfileAnchors) const;
  bool anchorsMatch(const FunctionId &IRAnchor,
                    const FunctionId &ProfileAnchor) const;
  // Record the callsite match states for profile staleness report, the result
  // is saved in FuncCallsiteMatchStates under \p FuncName.
  void recordCallsiteMatchStates(StringRef FuncName, const AnchorMap &IRAnchors,
                                 const AnchorMap &ProfileAnchors,
                                 const LocToLocMap *IRToProfileLocationMap);

  bool isMismatchState(const enum MatchState &State) {
    return State == MatchState::InitialMismatch ||
           State == MatchState::UnchangedMismatch ||
           State == MatchState::RemovedMatch;
  };

  bool isInitialState(const enum MatchState &State) {
    return State == MatchState::InitialMatch ||
           State == MatchState::InitialMismatch;
  };

  bool isFinalState(const enum MatchState &State) {
    return State == MatchState::UnchangedMatch ||
           State == MatchState::UnchangedMismatch ||
           State == MatchState::RecoveredMismatch ||
           State == MatchState::RemovedMatch;
  };

  void
  countCallGraphRecoveredSamples(const FunctionSamples &FS,
                                 DenseSet<FunctionId> &MatchedUnusedProfile);
  // Count the samples of checksum mismatched function for the top-level
  // function and all inlinees.
  void countMismatchedFuncSamples(const FunctionSamples &FS, bool IsTopLevel);
  // Count the number of mismatched or recovered callsites.
  void countMismatchCallsites(const FunctionSamples &FS);
  // Count the samples of mismatched or recovered callsites for top-level
  // function and all inlinees, each sample once. \p UnderRecovered is true
  // below a recovered callsite, whose inline tree samples are counted as
  // recovered except those mismatched below it. Returns the mismatched samples
  // counted in the inline tree of \p FS.
  uint64_t countMismatchedCallsiteSamples(const FunctionSamples &FS,
                                          bool UnderRecovered = false);
  void computeAndReportProfileStaleness();
  void UpdateWithSalvagedProfiles();

  LocToLocMap &getIRToProfileLocationMap(const FunctionSamples &FS) {
    return FuncMappings[FS.getFuncName()];
  }
  void distributeIRToProfileLocationMap();
  void distributeIRToProfileLocationMap(FunctionSamples &FS);
  LocToLocMap longestCommonSequence(const AnchorList &IRCallsiteAnchors,
                                    const AnchorList &ProfileCallsiteAnchors,
                                    bool MatchUnusedFunction);
  void matchNonCallsiteLocs(const LocToLocMap &AnchorMatchings,
                            const AnchorMap &IRAnchors,
                            LocToLocMap &IRToProfileLocationMap);
  void runStaleProfileMatching(StringRef FName, const AnchorMap &IRAnchors,
                               const AnchorMap &ProfileAnchors,
                               LocToLocMap &IRToProfileLocationMap,
                               bool RunCFGMatching, bool RunCGMatching);
  // If the function doesn't have profile, return the pointer to the function.
  bool functionHasProfile(const FunctionId &IRFuncName,
                          Function *&FuncWithoutProfile);
  bool isProfileUnused(const FunctionId &ProfileFuncName);
  bool functionMatchesProfileHelper(const Function &IRFunc,
                                    const FunctionId &ProfFunc);
  // Determine if the function matches profile. If FindMatchedProfileOnly is
  // set, only search the existing matched function. Otherwise, try matching the
  // two functions.
  bool functionMatchesProfile(const FunctionId &IRFuncName,
                              const FunctionId &ProfileFuncName,
                              bool FindMatchedProfileOnly);
  // Determine if the function matches profile by computing a similarity ratio
  // between two sequences of callsite anchors extracted from function and
  // profile. If it's above the threshold, the function matches the profile.
  bool functionMatchesProfile(Function &IRFunc, const FunctionId &ProfFunc,
                              bool FindMatchedProfileOnly);
  // Match the name of a callee without a function in the module (its code was
  // inlined and the function removed) to an unused profile by their demangled
  // base names, at an aligned callsite of a function's profile. Only after the
  // ThinLTO pre-link, where callees are functions the call graph matching sees.
  bool inlinedFunctionMatchesProfile(const FunctionId &IRFuncName,
                                     const FunctionId &ProfFuncName,
                                     bool FindMatchedProfileOnly);
  // Check if the IR callee is a new function, or the inlined code of one,
  // which has been matched to the profile callee by call graph matching.
  bool calleeMatchesProfile(const FunctionId &IRCalleeName,
                            const FunctionId &ProfCalleeName) const;
  // Return the demangled base name of \p FName, cached.
  StringRef getBaseName(StringRef FName);
  // Find functions that don't show in the profile or profile symbol list,
  // which are supposed to be new functions. We use them as the targets for
  // call graph matching.
  void findFunctionsWithoutProfile();
  // Match orphan IR functions to unused top-level profile entries by demangled
  // basename, without requiring a matched caller in the call graph.
  void matchFunctionsWithoutProfileByBasename();
};
} // end namespace llvm
#endif // LLVM_TRANSFORMS_IPO_SAMPLEPROFILEMATCHER_H
