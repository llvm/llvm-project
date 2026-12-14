//===-- CSPreInliner.cpp - Profile guided preinliner -------------- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CSPreInliner.h"
#include "ProfiledBinary.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Transforms/IPO/SampleProfile.h"
#include <cstdint>
#include <map>

#define DEBUG_TYPE "cs-preinliner"

using namespace llvm;
using namespace sampleprof;

STATISTIC(PreInlNumCSInlined,
          "Number of functions inlined with context sensitive profile");
STATISTIC(PreInlNumCSNotInlined,
          "Number of functions not inlined with context sensitive profile");
STATISTIC(PreInlNumCSICPRejected,
          "Number of indirect call target contexts not inlined because the "
          "pre-inliner ICP checks rejected them");
STATISTIC(PreInlNumCSDeferredContexts,
          "Number of context profiles kept out of a base profile until their "
          "caller decided whether to inline them");
STATISTIC(PreInlNumCSLateBaseRevisits,
          "Number of base profiles reconsidered after a late context merge");
STATISTIC(PreInlNumCSInlinedHitMinLimit,
          "Number of functions with FDO inline stopped due to min size limit");
STATISTIC(PreInlNumCSInlinedHitMaxLimit,
          "Number of functions with FDO inline stopped due to max size limit");
STATISTIC(
    PreInlNumCSInlinedHitGrowthLimit,
    "Number of functions with FDO inline stopped due to growth size limit");

// The switches specify inline thresholds used in SampleProfileLoader inlining.
// TODO: the actual threshold to be tuned here because the size here is based
// on machine code not LLVM IR.
namespace llvm {
cl::opt<bool> EnableCSPreInliner(
    "csspgo-preinliner", cl::Hidden, cl::init(true),
    cl::desc("Run a global pre-inliner to merge context profile based on "
             "estimated global top-down inline decisions"));

cl::opt<bool> UseContextCostForPreInliner(
    "use-context-cost-for-preinliner", cl::Hidden, cl::init(true),
    cl::desc("Use context-sensitive byte size cost for preinliner decisions"));

cl::opt<bool> CSPreinlHonorICPLimits(
    "csspgo-preinliner-honor-icp-limits", cl::Hidden, cl::init(true),
    cl::desc("Apply indirect-call promotion checks when selecting contexts "
             "for pre-inlining (see "
             "-sample-profile-icp-relative-hotness)."));
} // namespace llvm

static cl::opt<bool> CSPreinlDeferPendingContexts(
    "csspgo-preinliner-defer-pending-contexts", cl::Hidden, cl::init(true),
    cl::desc("Wait for the caller's pre-inline decision before merging a "
             "context into its base profile. A cycle or a cold edge omitted "
             "from the call graph can put the callee before its caller."));

static cl::opt<bool> SamplePreInlineReplay(
    "csspgo-replay-preinline", cl::Hidden, cl::init(false),
    cl::desc(
        "Replay previous inlining and adjust context profile accordingly"));

static cl::opt<int> CSPreinlMultiplierForPrevInl(
    "csspgo-preinliner-multiplier-for-previous-inlining", cl::Hidden,
    cl::init(100),
    cl::desc(
        "Multiplier to bump up callsite threshold for previous inlining."));

CSPreInliner::CSPreInliner(SampleContextTracker &Tracker,
                           ProfiledBinary &Binary, ProfileSummary *Summary)
    : UseContextCost(UseContextCostForPreInliner),
      DeferPendingContexts(CSPreinlDeferPendingContexts),
      // TODO: Pass in a guid-to-name map in order for
      // ContextTracker.getFuncNameFor to work, if `Profiles` can have md5 codes
      // as their profile context.
      ContextTracker(Tracker), Binary(Binary), Summary(Summary) {
  // Set default preinliner hot/cold call site threshold tuned with CSSPGO.
  // for good performance with reasonable profile size.
  SampleProfileInlineOptions Defaults;
  Defaults.HotCallSiteThreshold = 1500;
  Defaults.ColdCallSiteThreshold = 0;
  Defaults.LimitMax = 50000;
  InlineOpts = SampleProfileLoaderPass::getInlineOptions(
      Binary.getLibraryOptions(), Defaults);

  // Use the contextless summary computed before pre-inlining. The loader uses
  // the emitted nested profile, whose summary depends on our inline decisions
  // and can give a lower hot threshold.
  //
  // We deliberately keep the contextless threshold here. Using a lower estimate
  // could allow more indirect targets to consume the caller's inline size
  // budget, leaving less room for other profitable callees. Rejecting a context
  // here leaves it on the existing base-profile merge path, so its samples can
  // still guide optimization of the out-of-line function. The loader continues
  // to apply its own hotness check.
  HotCountThreshold = ProfileSummaryBuilder::getHotCountThreshold(
      Summary->getDetailedSummary());
}

std::vector<FunctionId> CSPreInliner::buildTopDownOrder() {
  std::vector<FunctionId> Order;
  // Trim cold edges to get a more stable call graph. This allows for a more
  // stable top-down order which in turns helps the stablity of the generated
  // profile from run to run.
  uint64_t ColdCountThreshold = ProfileSummaryBuilder::getColdCountThreshold(
      (Summary->getDetailedSummary()));
  ProfiledCallGraph ProfiledCG(ContextTracker, ColdCountThreshold);

  // Now that we have a profiled call graph, construct top-down order
  // by building up SCC and reversing SCC order.
  scc_iterator<ProfiledCallGraph *> I = scc_begin(&ProfiledCG);
  while (!I.isAtEnd()) {
    auto Range = *I;
    if (InlineOpts.SortProfiledSCC) {
      // Sort nodes in one SCC based on callsite hotness.
      scc_member_iterator<ProfiledCallGraph *> SI(*I);
      Range = *SI;
    }
    for (auto *Node : Range) {
      if (Node != ProfiledCG.getEntryNode())
        Order.push_back(Node->Name);
    }
    ++I;
  }
  std::reverse(Order.begin(), Order.end());

  return Order;
}

// Find indirect call targets to exclude from the pre-inline plan. Apply the
// loader's promotion limits, using the contextless hot threshold as described
// in the constructor. The loader (see
// inlineHotFunctionsWithPriority) walks a call's targets from hottest to
// coldest and promotes one only if it's hot, is at least
// ICPRelativeHotness percent of the site total (once the first
// ICPRelativeHotnessSkip targets are promoted), and fewer than
// ICPMaxProm targets have been promoted so far. Keep rejected targets
// out of the caller's inline size budget and leave their contexts for merging
// into their base profiles.
//
// Inlining a target in the profile replaces its call-target count with its
// head-sample estimate. This can change the total used by the percentage check.
// Accept the target only if it and all previously accepted targets still pass.
// Otherwise, reject this target and the remaining, colder targets.
DenseSet<const ContextTrieNode *>
CSPreInliner::getICPRejectedCallees(ContextTrieNode *CallerNode,
                                    const FunctionSamples *CallerSamples) {
  DenseSet<const ContextTrieNode *> Rejected;
  // Only a pseudo probe identifies a single call instruction. With line-based
  // profiles, distinct direct calls on one source line share a call site, so
  // several targets there do not imply an indirect call.
  if (!CSPreinlHonorICPLimits || SamplePreInlineReplay ||
      !FunctionSamples::ProfileIsProbeBased)
    return Rejected;

  struct Target {
    ContextTrieNode *Node;
    uint64_t HeadCount;
    uint64_t CallTargetCount = 0;
  };
  uint64_t CallerGUID = CallerNode->getFuncName().getHashCode();
  std::map<LineLocation, SmallVector<Target, 4>> CallSites;
  for (auto &Child : CallerNode->getAllChildContext()) {
    ContextTrieNode *CalleeNode = &Child.second;
    FunctionSamples *CalleeSamples = CalleeNode->getFunctionSamples();
    if (!CalleeSamples)
      continue;
    // Apply ICP checks only when a decoded probe identifies an indirect call.
    // Multiple targets alone are not enough: a direct call can record several
    // functions when inline frames are lost. Without a matching probe, leave
    // the inline decision to the existing size and hotness checks.
    LineLocation CallSite = CalleeNode->getCallSiteLoc();
    if (!Binary.isIndirectCallProbe(CallerGUID, CallSite.LineOffset))
      continue;
    CallSites[CallSite].push_back(
        {CalleeNode, CalleeSamples->getHeadSamplesEstimate()});
  }

  for (auto &[CallSite, Callees] : CallSites) {
    // Site total with every target outlined, i.e. the raw call target map.
    uint64_t SiteTotal = 0;
    if (auto CallTargets = CallerSamples->findCallTargetMapAt(CallSite)) {
      for (const auto &[Name, Count] : *CallTargets)
        SiteTotal += Count;
      for (Target &T : Callees) {
        auto It = CallTargets->find(T.Node->getFuncName());
        if (It != CallTargets->end())
          T.CallTargetCount = It->second;
      }
    }

    llvm::sort(Callees, [](const Target &L, const Target &R) {
      if (L.HeadCount != R.HeadCount)
        return L.HeadCount > R.HeadCount;
      return L.Node->getFunctionSamples()->getGUID() <
             R.Node->getFunctionSamples()->getGUID();
    });
    LLVM_DEBUG(dbgs() << "  Indirect call site " << CallSite.LineOffset << "."
                      << CallSite.Discriminator << ": " << Callees.size()
                      << " profiled targets, total count " << SiteTotal
                      << "\n");
    size_t MaxAccepted =
        std::min<size_t>(Callees.size(), InlineOpts.ICPMaxProm);
    size_t NumAccepted = 0;
    for (; NumAccepted < MaxAccepted; ++NumAccepted) {
      const Target &T = Callees[NumAccepted];
      if (T.HeadCount < HotCountThreshold)
        break;
      uint64_t NewTotal = SiteTotal - T.CallTargetCount + T.HeadCount;
      // Callees are sorted by head count, so if this target passes, so do the
      // previously accepted ones.
      if (NumAccepted >= InlineOpts.ICPRelativeHotnessSkip &&
          T.HeadCount * 100 < NewTotal * InlineOpts.ICPRelativeHotness)
        break;
      SiteTotal = NewTotal;
    }
    for (size_t I = NumAccepted; I < Callees.size(); ++I) {
      const Target &T = Callees[I];
      Rejected.insert(T.Node);
      LLVM_DEBUG(dbgs() << "    Rejected by pre-inliner ICP checks: "
                        << ContextTracker.getContextString(T.Node) << " (head "
                        << T.HeadCount << ", site total " << SiteTotal
                        << ")\n");
    }
  }
  return Rejected;
}

bool CSPreInliner::getInlineCandidates(ProfiledCandidateQueue &CQueue,
                                       const FunctionSamples *CallerSamples,
                                       unsigned &InlinedSize) {
  assert(CallerSamples && "Expect non-null caller samples");
  ExpandedProfiles.insert(CallerSamples);

  // Ideally we want to consider everything a function calls, but as far as
  // context profile is concerned, only those frames that are children of
  // current one in the trie is relavent. So we walk the trie instead of call
  // targets from function profile.
  ContextTrieNode *CallerNode =
      ContextTracker.getContextNodeForProfile(CallerSamples);
  DenseSet<const ContextTrieNode *> ICPRejected =
      getICPRejectedCallees(CallerNode, CallerSamples);

  bool HasNewCandidate = false;
  for (auto &Child : CallerNode->getAllChildContext()) {
    ContextTrieNode *CalleeNode = &Child.second;
    FunctionSamples *CalleeSamples = CalleeNode->getFunctionSamples();
    if (!CalleeSamples)
      continue;
    // A revisit can change the relative hotness of indirect targets. Charge
    // an inline already in the profile even if it is no longer a candidate.
    // Its children may also have received samples in the late merge.
    if (CalleeSamples->getContext().hasState(InlinedContext)) {
      InlinedSize += getFuncSize(CalleeNode);
      getInlineCandidates(CQueue, CalleeSamples, InlinedSize);
      continue;
    }
    // Apply the promotion checks before considering a new inline.
    if (ICPRejected.contains(CalleeNode)) {
      ++PreInlNumCSICPRejected;
      continue;
    }

    // Call site count is more reliable, so we look up the corresponding call
    // target profile in caller's context profile to retrieve call site count.
    uint64_t CalleeEntryCount = CalleeSamples->getHeadSamplesEstimate();
    uint64_t CallsiteCount = 0;
    LineLocation Callsite = CalleeNode->getCallSiteLoc();
    if (auto CallTargets = CallerSamples->findCallTargetMapAt(Callsite)) {
      auto It = CallTargets->find(CalleeSamples->getFunction());
      if (It != CallTargets->end())
        CallsiteCount = It->second;
    }

    // TODO: call site and callee entry count should be mostly consistent, add
    // check for that.
    HasNewCandidate = true;
    CQueue.emplace(CalleeSamples, std::max(CallsiteCount, CalleeEntryCount),
                   getFuncSize(CalleeNode));
  }

  return HasNewCandidate;
}

uint32_t CSPreInliner::getFuncSize(const ContextTrieNode *ContextNode) {
  if (UseContextCost)
    return Binary.getFuncSizeForContext(ContextNode);

  return ContextNode->getFunctionSamples()->getBodySamples().size();
}

bool CSPreInliner::shouldInline(ProfiledInlineCandidate &Candidate) {
  bool WasInlined =
      Candidate.CalleeSamples->getContext().hasAttribute(ContextWasInlined);
  // If replay inline is requested, simply follow the inline decision of the
  // profiled binary.
  if (SamplePreInlineReplay)
    return WasInlined;

  unsigned int SampleThreshold = InlineOpts.ColdCallSiteThreshold;
  uint64_t ColdCountThreshold = ProfileSummaryBuilder::getColdCountThreshold(
      (Summary->getDetailedSummary()));

  if (Candidate.CallsiteCount <= ColdCountThreshold)
    SampleThreshold = InlineOpts.ColdCallSiteThreshold;
  else {
    // Linearly adjust threshold based on normalized hotness, i.e, a value in
    // [0,1]. Use 10% cutoff instead of the max count as the normalization
    // upperbound for stability.
    double NormalizationUpperBound =
        ProfileSummaryBuilder::getEntryForPercentile(
            Summary->getDetailedSummary(), 100000 /* 10% */)
            .MinCount;
    double NormalizationLowerBound = ColdCountThreshold;
    double NormalizedHotness =
        (Candidate.CallsiteCount - NormalizationLowerBound) /
        (NormalizationUpperBound - NormalizationLowerBound);
    if (NormalizedHotness > 1.0)
      NormalizedHotness = 1.0;
    // Add 1 to ensure hot callsites get a non-zero threshold, which could
    // happen when the cold call site threshold is 0. This is when we do not
    // want any inlining for cold callsites.
    SampleThreshold =
        InlineOpts.HotCallSiteThreshold * NormalizedHotness * 100 +
        InlineOpts.ColdCallSiteThreshold + 1;
    // Bump up the threshold to favor previous compiler inline decision. The
    // compiler has more insight and knowledge about functions based on their IR
    // and attribures and should be able to make a more reasonable inline
    // decision.
    if (WasInlined)
      SampleThreshold *= CSPreinlMultiplierForPrevInl;
  }

  return (Candidate.SizeCost < SampleThreshold);
}

CSPreInliner::MergeStatus
CSPreInliner::getMergeStatus(FunctionSamples *CSamples, FunctionId Name) {
  // The context was already inlined into its caller or merged into its base.
  SampleContext &Context = CSamples->getContext();
  if (Context.hasState(InlinedContext) || Context.hasState(MergedContext))
    return MergeStatus::Done;

  // A top-level profile is a base profile itself, so there is nothing to merge.
  ContextTrieNode *Root = &ContextTracker.getRootContext();
  ContextTrieNode *Parent =
      ContextTracker.getContextNodeForProfile(CSamples)->getParentContext();
  if (Parent == Root)
    return MergeStatus::Done;

  // The context can merge now if its parent context has no profile, because
  // then nothing can inline it, or if the parent context has already queued
  // its children as inline candidates, because then the parent decided not to
  // inline it. This checks the parent context profile, not the parent
  // function: in G -> R -> F, the context G:R:F waits for the context G:R even
  // if the base profile of R was already processed.
  const FunctionSamples *ParentSamples = Parent->getFunctionSamples();
  if (!ParentSamples || ExpandedProfiles.contains(ParentSamples))
    return MergeStatus::Ready;

  // A recursive copy, where Name already appears above the context, can merge
  // now too, as it did before: it cannot be inlined back into Name. This also
  // guarantees that a pending context is never inside a subtree that
  // getBaseSamplesFor(Name) moves.
  for (ContextTrieNode *Ancestor = Parent; Ancestor != Root;
       Ancestor = Ancestor->getParentContext())
    if (Ancestor->getFuncName() == Name)
      return MergeStatus::Ready;

  // The parent context has a profile and has not decided yet.
  return MergeStatus::Pending;
}

FunctionSamples *CSPreInliner::getBaseSamplesForProcessing(FunctionId Name) {
  if (!DeferPendingContexts)
    return ContextTracker.getBaseSamplesFor(Name);

  // In a recursive call graph a callee can be processed before its caller.
  // Merging all of the callee's contexts into its base profile at that point
  // takes the caller's contexts away before the caller had a chance to inline
  // them. Hide contexts whose parent has not decided yet: the tracker skips
  // MergedContext profiles, and the state is cleared right after the merge.
  SmallVector<std::pair<FunctionSamples *, const FunctionSamples *>, 8> Pending;
  for (FunctionSamples *CSamples :
       ContextTracker.getFuncToCtxtProfiles()[Name]) {
    if (getMergeStatus(CSamples, Name) != MergeStatus::Pending)
      continue;
    CSamples->getContext().setState(MergedContext);
    Pending.emplace_back(CSamples,
                         ContextTracker.getContextNodeForProfile(CSamples)
                             ->getParentContext()
                             ->getFunctionSamples());
  }
  FunctionSamples *FSamples = ContextTracker.getBaseSamplesFor(Name);
  for (const auto &[CSamples, ParentSamples] : Pending) {
    assert(ContextTracker.getContextNodeForProfile(CSamples)
                   ->getParentContext()
                   ->getFunctionSamples() == ParentSamples &&
           "Pending context was moved by the base profile merge");
    CSamples->getContext().clearState(MergedContext);
  }
  if (!Pending.empty())
    FuncsWithDeferredContexts.insert(Name);
  PreInlNumCSDeferredContexts += Pending.size();
  return FSamples;
}

void CSPreInliner::mergeRemainingContexts(ArrayRef<FunctionId> Order) {
  // A deferred context that its caller did not inline still has to reach its
  // base profile, and so do contexts carried along by such merges. The late
  // samples can turn a cold call site in the base hot, so process the base
  // again instead of only merging. A caller is settled before its children
  // because a context only becomes ready once its parent has decided. Each
  // revisit moves at least one nested context to the top level, so this ends.
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (FunctionId Name : Order) {
      if (none_of(ContextTracker.getFuncToCtxtProfiles()[Name],
                  [&](FunctionSamples *CSamples) {
                    return getMergeStatus(CSamples, Name) == MergeStatus::Ready;
                  }))
        continue;
      ++PreInlNumCSLateBaseRevisits;
      processFunction(Name);
      Changed = true;
    }
  }
}

void CSPreInliner::processFunction(const FunctionId Name) {
  FunctionSamples *FSamples = getBaseSamplesForProcessing(Name);
  if (!FSamples)
    return;

  unsigned FuncSize =
      getFuncSize(ContextTracker.getContextNodeForProfile(FSamples));
  unsigned FuncFinalSize = FuncSize;
  unsigned SizeLimit = FuncSize * InlineOpts.GrowthLimit;
  SizeLimit = std::min(SizeLimit, InlineOpts.LimitMax);
  SizeLimit = std::max(SizeLimit, InlineOpts.LimitMin);

  LLVM_DEBUG(dbgs() << "Process " << Name
                    << " for context-sensitive pre-inlining (pre-inline size: "
                    << FuncSize << ", size limit: " << SizeLimit << ")\n");

  ProfiledCandidateQueue CQueue;
  getInlineCandidates(CQueue, FSamples, FuncFinalSize);

  while (!CQueue.empty() && FuncFinalSize < SizeLimit) {
    ProfiledInlineCandidate Candidate = CQueue.top();
    CQueue.pop();
    bool ShouldInline = false;
    if ((ShouldInline = shouldInline(Candidate))) {
      // We mark context as inlined as the corresponding context profile
      // won't be merged into that function's base profile.
      ++PreInlNumCSInlined;
      ContextTracker.markContextSamplesInlined(Candidate.CalleeSamples);
      Candidate.CalleeSamples->getContext().setAttribute(
          ContextShouldBeInlined);
      FuncFinalSize += Candidate.SizeCost;
      getInlineCandidates(CQueue, Candidate.CalleeSamples, FuncFinalSize);
    } else {
      ++PreInlNumCSNotInlined;
    }
    LLVM_DEBUG(
        dbgs() << (ShouldInline ? "  Inlined" : "  Outlined")
               << " context profile for: "
               << ContextTracker.getContextString(*Candidate.CalleeSamples)
               << " (callee size: " << Candidate.SizeCost
               << ", call count:" << Candidate.CallsiteCount << ")\n");
  }

  if (!CQueue.empty()) {
    if (SizeLimit == InlineOpts.LimitMax)
      ++PreInlNumCSInlinedHitMaxLimit;
    else if (SizeLimit == InlineOpts.LimitMin)
      ++PreInlNumCSInlinedHitMinLimit;
    else
      ++PreInlNumCSInlinedHitGrowthLimit;
  }

  LLVM_DEBUG({
    if (!CQueue.empty())
      dbgs() << "  Inline candidates ignored due to size limit (inliner "
                "original size: "
             << FuncSize << ", inliner final size: " << FuncFinalSize
             << ", size limit: " << SizeLimit << ")\n";

    while (!CQueue.empty()) {
      ProfiledInlineCandidate Candidate = CQueue.top();
      CQueue.pop();
      bool WasInlined =
          Candidate.CalleeSamples->getContext().hasAttribute(ContextWasInlined);
      dbgs() << "    "
             << ContextTracker.getContextString(*Candidate.CalleeSamples)
             << " (candidate size:" << Candidate.SizeCost
             << ", call count: " << Candidate.CallsiteCount << ", previously "
             << (WasInlined ? "inlined)\n" : "not inlined)\n");
    }
  });
}

void CSPreInliner::run() {
#ifndef NDEBUG
  auto printProfileNames = [](SampleContextTracker &ContextTracker,
                              bool IsInput) {
    uint32_t Size = 0;
    for (auto *Node : ContextTracker) {
      FunctionSamples *FSamples = Node->getFunctionSamples();
      if (FSamples) {
        Size++;
        dbgs() << "  [" << ContextTracker.getContextString(Node) << "] "
               << FSamples->getTotalSamples() << ":"
               << FSamples->getHeadSamples() << "\n";
      }
    }
    dbgs() << (IsInput ? "Input" : "Output") << " context-sensitive profiles ("
           << Size << " total):\n";
  };
#endif

  LLVM_DEBUG(printProfileNames(ContextTracker, true));

  // Execute global pre-inliner to estimate a global top-down inline
  // decision and merge profiles accordingly. This helps with profile
  // merge for ThinLTO otherwise we won't be able to merge profiles back
  // to base profile across module/thin-backend boundaries.
  // It also helps better compress context profile to control profile
  // size, as we now only need context profile for functions going to
  // be inlined.
  std::vector<FunctionId> Order = buildTopDownOrder();
  for (FunctionId FuncName : Order)
    processFunction(FuncName);
  if (DeferPendingContexts) {
    // Contexts are only moved or merged, never created, so a nested context
    // that is still undecided after the main pass was deferred, and only
    // functions that deferred a context need another look.
    erase_if(Order, [&](FunctionId Name) {
      return !FuncsWithDeferredContexts.contains(Name);
    });
    mergeRemainingContexts(Order);
  }

  // Not inlined context profiles are merged into its base, so we can
  // trim out such profiles from the output.
  for (auto *Node : ContextTracker) {
    FunctionSamples *FProfile = Node->getFunctionSamples();
    if (FProfile &&
        (Node->getParentContext() != &ContextTracker.getRootContext() &&
         !FProfile->getContext().hasState(InlinedContext))) {
      assert(!DeferPendingContexts &&
             "A nested profile was neither inlined nor merged into its base");
      Node->setFunctionSamples(nullptr);
    }
  }
  FunctionSamples::ProfileIsPreInlined = true;

  LLVM_DEBUG(printProfileNames(ContextTracker, false));
}
