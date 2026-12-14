//===- SampleProfileThinLink.cpp - Sample profile in the thin link --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements applySampleProfileInlineContexts, see the header.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/IPO/SampleProfileThinLink.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/ModuleSummaryIndex.h"
#include "llvm/ProfileData/ProfileCommon.h"
#include "llvm/ProfileData/SampleProf.h"
#include "llvm/ProfileData/SampleProfReader.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace sampleprof;

#define DEBUG_TYPE "sample-profile-thin-link"

STATISTIC(NumContextsApplied,
          "Number of inline contexts of the sample profile applied to "
          "functions in the thin link");
STATISTIC(NumCriticalEdges, "Number of call edges marked critical from the "
                            "inline contexts of the sample profile");
STATISTIC(NumDemotedEdges, "Number of critical call edges demoted to hot as "
                           "they are not inlined in the inline contexts of the "
                           "sample profile");

static cl::opt<bool> ApplySampleProfileInlineContexts(
    "thinlto-apply-sample-profile-inline-contexts", cl::init(true), cl::Hidden,
    cl::desc("In the thin link, mark the critical call edges of the functions "
             "inlined into top-level functions in the sample profile from "
             "their inline contexts there"));

using HotnessType = CalleeInfo::HotnessType;

namespace {
/// The functions in the index with a sample profile context, and the top-level
/// functions (roots) whose profiles have them inlined.
class InlineContextApplier {
public:
  InlineContextApplier(ModuleSummaryIndex &Index) : Index(Index) {}

  /// Collect the sample profile contexts from the summaries. Return false if
  /// there is none.
  bool collect();

  /// The GUIDs of the profile names of the roots, sorted.
  SmallVector<GlobalValue::GUID> getRootProfileGUIDs() const;

  /// Walk the inline frames of the profile \p RootFS of the root \p Root, of
  /// profile name GUID \p RootGUID, and record the contexts to apply.
  void walk(GlobalValue::GUID RootGUID, ValueInfo Root,
            const FunctionSamples &RootFS, uint64_t HotThreshold);

  /// Mark the call edges recorded by walk() critical.
  void apply();

  /// Return the function in the index whose profile name has GUID \p GUID, or
  /// an empty ValueInfo if there is none or it is ambiguous. If \p Caller is
  /// given, only consider the functions that it calls.
  ValueInfo getFunction(GlobalValue::GUID GUID,
                        ValueInfo Caller = ValueInfo()) const;

private:
  void walk(GlobalValue::GUID RootGUID, ValueInfo Root, ValueInfo Caller,
            const FunctionSamples &CallerFS, uint64_t HotThreshold);
  static bool hasCallEdge(ValueInfo Caller, ValueInfo Callee);
  void setCriticalEdges(ValueInfo Caller, ArrayRef<ValueInfo> Callees,
                        bool DemoteOthers);

  ModuleSummaryIndex &Index;
  /// The functions of each profile name GUID recorded in the summaries, as the
  /// GUID of a function may differ from the GUID of its profile name, e.g.
  /// for stale profile matched or local functions. Local functions of the same
  /// name in different modules share a profile name, unless their names are
  /// made unique, e.g. with -funique-internal-linkage-names.
  DenseMap<GlobalValue::GUID, SmallVector<ValueInfo, 1>> ProfileToFunction;
  /// The roots recorded for each function, as profile name GUIDs.
  DenseMap<ValueInfo, SmallVector<GlobalValue::GUID, 1>> FunctionRoots;
  /// For each function to apply contexts to, the profile name GUIDs of the
  /// functions inlined into it in those contexts.
  MapVector<ValueInfo, DenseSet<GlobalValue::GUID>> InlinedInContexts;
  /// The (root, function) edges to mark critical.
  MapVector<ValueInfo, SmallVector<ValueInfo, 1>> RootEdges;
};
} // namespace

bool InlineContextApplier::collect() {
  for (const auto &Entry : Index) {
    ValueInfo VI = Index.getValueInfo(Entry);
    for (const auto &Summary : VI.getSummaryList()) {
      const auto *FS = dyn_cast<FunctionSummary>(Summary.get());
      if (!FS)
        continue;
      const FunctionSummary::SampleProfileContext *Context =
          FS->getSampleProfileContext();
      if (!Context)
        continue;
      auto &Functions = ProfileToFunction[Context->ProfileGUID];
      if (!is_contained(Functions, VI))
        Functions.push_back(VI);
      auto &Roots = FunctionRoots[VI];
      for (GlobalValue::GUID Root : Context->InlineContextRoots)
        if (!is_contained(Roots, Root))
          Roots.push_back(Root);
    }
  }
  return !FunctionRoots.empty();
}

SmallVector<GlobalValue::GUID>
InlineContextApplier::getRootProfileGUIDs() const {
  DenseSet<GlobalValue::GUID> Seen;
  SmallVector<GlobalValue::GUID> Roots;
  for (const auto &[VI, FunctionRootGUIDs] : FunctionRoots)
    for (GlobalValue::GUID Root : FunctionRootGUIDs)
      if (Seen.insert(Root).second)
        Roots.push_back(Root);
  llvm::sort(Roots);
  return Roots;
}

ValueInfo InlineContextApplier::getFunction(GlobalValue::GUID GUID,
                                            ValueInfo Caller) const {
  SmallVector<ValueInfo, 1> Candidates;
  if (auto It = ProfileToFunction.find(GUID); It != ProfileToFunction.end()) {
    Candidates = It->second;
  } else {
    // A function without a recorded context. As in the function import, find
    // a local function by the GUID of its name without the file name prefix,
    // which is the GUID of its profile name.
    ValueInfo VI = Index.getValueInfo(GUID);
    if (!VI || VI.getSummaryList().empty())
      if (GlobalValue::GUID LocalGUID = Index.getGUIDFromOriginalID(GUID))
        VI = Index.getValueInfo(LocalGUID);
    if (VI)
      Candidates.push_back(VI);
  }
  if (Caller)
    erase_if(Candidates,
             [&](ValueInfo VI) { return !hasCallEdge(Caller, VI); });
  return Candidates.size() == 1 ? Candidates.front() : ValueInfo();
}

bool InlineContextApplier::hasCallEdge(ValueInfo Caller, ValueInfo Callee) {
  for (const auto &Summary : Caller.getSummaryList())
    if (const auto *FS = dyn_cast<FunctionSummary>(Summary->getBaseObject()))
      for (const auto &[CalleeVI, Info] : FS->calls())
        if (CalleeVI == Callee)
          return true;
  return false;
}

void InlineContextApplier::walk(GlobalValue::GUID RootGUID, ValueInfo Root,
                                const FunctionSamples &RootFS,
                                uint64_t HotThreshold) {
  walk(RootGUID, Root, Root, RootFS, HotThreshold);
}

void InlineContextApplier::walk(GlobalValue::GUID RootGUID, ValueInfo Root,
                                ValueInfo Caller,
                                const FunctionSamples &CallerFS,
                                uint64_t HotThreshold) {
  for (const auto &[Loc, Callees] : CallerFS.getCallsiteSamples()) {
    for (const FunctionSamples &CalleeFS : make_second_range(Callees)) {
      // Only hot contexts are imported, see findInlinedFunctions().
      if (CalleeFS.getTotalSamples() <= HotThreshold)
        continue;
      // The inline frame must match a call edge of its caller.
      GlobalValue::GUID CalleeGUID = CalleeFS.getFunction().getHashCode();
      ValueInfo Callee = getFunction(CalleeGUID, Caller);
      if (!Callee)
        continue;
      auto It = FunctionRoots.find(Callee);
      if (It == FunctionRoots.end() || !is_contained(It->second, RootGUID)) {
        walk(RootGUID, Root, Callee, CalleeFS, HotThreshold);
        continue;
      }
      // The first function on the chain inlined into the root: apply the
      // root's profile context of it, which covers the frames below.
      LLVM_DEBUG(dbgs() << "Apply the inline context of root " << RootGUID
                        << " to " << CalleeGUID << "\n");
      ++NumContextsApplied;
      HashKeyMap<DenseMap, FunctionId, Function *> NoSymbols;
      // Several roots for the same function are combined. If more than one
      // root's context matches the function, its critical edges are the union
      // of what's inlined in each.
      DenseSet<GlobalValue::GUID> &Inlined = InlinedInContexts[Callee];
      CalleeFS.findInlinedFunctions(Inlined, NoSymbols, HotThreshold);
      Inlined.erase(CalleeGUID);
      SmallVector<ValueInfo, 1> &Edges = RootEdges[Root];
      if (!is_contained(Edges, Callee))
        Edges.push_back(Callee);
    }
  }
}

void InlineContextApplier::setCriticalEdges(ValueInfo Caller,
                                            ArrayRef<ValueInfo> Callees,
                                            bool DemoteOthers) {
  for (const auto &Summary : Caller.getSummaryList()) {
    auto *FS = dyn_cast<FunctionSummary>(Summary.get());
    if (!FS)
      continue;
    SmallVector<FunctionSummary::EdgeTy, 0> &Calls = FS->mutableCalls();
    DenseSet<ValueInfo> ToAdd(llvm::from_range, Callees);
    for (auto &[CalleeVI, Info] : Calls) {
      if (ToAdd.erase(CalleeVI)) {
        if (Info.getHotness() != HotnessType::Critical) {
          Info.updateHotness(HotnessType::Critical);
          ++NumCriticalEdges;
        }
      } else if (DemoteOthers && Info.getHotness() == HotnessType::Critical) {
        Info.Hotness = static_cast<uint32_t>(HotnessType::Hot);
        ++NumDemotedEdges;
      }
    }
    for (ValueInfo Callee : Callees) {
      if (!ToAdd.contains(Callee))
        continue;
      Calls.push_back({Callee, CalleeInfo(HotnessType::Critical,
                                          /*HasTC=*/false)});
      ++NumCriticalEdges;
    }
  }
}

void InlineContextApplier::apply() {
  // Mark the root edges first, so that the inline contexts applied to a
  // function that is also a root decide its critical edges.
  for (auto &[Root, Functions] : RootEdges)
    setCriticalEdges(Root, Functions, /*DemoteOthers=*/false);
  for (auto &[VI, GUIDs] : InlinedInContexts) {
    SmallVector<GlobalValue::GUID> Sorted(GUIDs.begin(), GUIDs.end());
    llvm::sort(Sorted);
    SmallVector<ValueInfo> Callees;
    for (GlobalValue::GUID GUID : Sorted) {
      // A function not found in the index, e.g. defined outside of the link,
      // gets an edge to its profile name GUID as in pre-link, which the import
      // ignores without a summary. computeDeadSymbolsAndUpdateIndirectCalls()
      // still redirects it to a local function of that original name GUID.
      ValueInfo Callee = getFunction(GUID);
      Callees.push_back(Callee ? Callee : Index.getOrInsertValueInfo(GUID));
    }
    setCriticalEdges(VI, Callees, /*DemoteOthers=*/true);
  }
}

Error llvm::applySampleProfileInlineContexts(ModuleSummaryIndex &Index,
                                             StringRef ProfileFile,
                                             StringRef RemappingFile) {
  if (!ApplySampleProfileInlineContexts || ProfileFile.empty())
    return Error::success();
  InlineContextApplier Applier(Index);
  if (!Applier.collect())
    return Error::success();

  LLVMContext Ctx;
  auto FS = vfs::getRealFileSystem();
  auto ReaderOrErr = SampleProfileReader::create(ProfileFile.str(), Ctx, *FS,
                                                 FSDiscriminatorPass::Base,
                                                 RemappingFile.str());
  if (std::error_code EC = ReaderOrErr.getError())
    return createFileError(ProfileFile, EC);
  std::unique_ptr<SampleProfileReader> Reader = std::move(*ReaderOrErr);
  if (std::error_code EC = Reader->read())
    return createFileError(ProfileFile, EC);
  // The inline context roots are not recorded for context-sensitive profiles.
  if (Reader->profileIsCS())
    return Error::success();
  uint64_t HotThreshold = ProfileSummaryBuilder::getHotCountThreshold(
      Reader->getSummary().getDetailedSummary());

  SampleProfileMap &Profiles = Reader->getProfiles();
  for (GlobalValue::GUID RootGUID : Applier.getRootProfileGUIDs()) {
    ValueInfo Root = Applier.getFunction(RootGUID);
    if (!Root)
      continue;
    auto It = Profiles.find(SampleContext(FunctionId(RootGUID)));
    if (It == Profiles.end())
      continue;
    Applier.walk(RootGUID, Root, It->second, HotThreshold);
  }
  Applier.apply();
  return Error::success();
}
