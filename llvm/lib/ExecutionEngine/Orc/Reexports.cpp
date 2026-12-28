//===------- Reexports.cpp - Symbol alias and re-export utilities ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/Reexports.h"
#include "llvm/ExecutionEngine/Orc/DebugUtils.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "orc"

namespace llvm::orc {

ReexportsMaterializationUnit::ReexportsMaterializationUnit(
    JITDylib *SourceJD, JITDylibLookupFlags SourceJDLookupFlags,
    SymbolAliasMap Aliases)
    : MaterializationUnit(extractFlags(Aliases)), SourceJD(SourceJD),
      SourceJDLookupFlags(SourceJDLookupFlags), Aliases(std::move(Aliases)) {}

StringRef ReexportsMaterializationUnit::getName() const {
  return "<Reexports>";
}

static void reportAndFail(MaterializationResponsibility &R, Error Err) {
  R.getExecutionSession().reportError(std::move(Err));
  R.failMaterialization();
}

/// Returns true if a lookup of To from From would succeed.
static bool isValidLink(const SymbolAliasMapEntry &From,
                        const SymbolAliasMapEntry &To,
                        JITDylibLookupFlags SourceJDLookupFlags) {
  // Check this chain link to make sure that it doesn't point at a
  // non-exported symbol if MatchExportedSymbolsOnly is specified.
  if (SourceJDLookupFlags == JITDylibLookupFlags::MatchExportedSymbolsOnly &&
      !To.AliasFlags.isExported())
    return false;

  // Check this link in the chain to make sure that it's not a regular
  // symbol pointing at a side-effects-only symbol. (side-effects only
  // symbols have no address, so there'd be no way to assign an address
  // to the ordinary alias).
  if (!From.AliasFlags.hasMaterializationSideEffectsOnly() &&
      To.AliasFlags.hasMaterializationSideEffectsOnly())
    return false;

  return true;
}

/// Make an error describing the cycle in Aliases that includes Start.
static Error makeCycleError(const SymbolAliasMap &Aliases,
                            const SymbolStringPtr &Start) {
  std::string ErrMsg = "Cannot materialize alias cycle '";
  auto CurCycleAlias = Start;
  do {
    ErrMsg += *CurCycleAlias;
    ErrMsg += "' -> '";
    assert(Aliases.count(CurCycleAlias) && "CurCycleAlias not on cycle?");
    CurCycleAlias = Aliases.lookup(CurCycleAlias).Aliasee;
  } while (CurCycleAlias != Start);
  ErrMsg += *CurCycleAlias;
  ErrMsg += "'";
  return make_error<StringError>(std::move(ErrMsg), inconvertibleErrorCode());
}

/// Remove the aliases on Chain from Request (recording them in Failed),
/// delegate them to a new MaterializationResponsibility and fail it, reporting
/// Err if it's a failure value. Returns false if R had to be failed.
static bool failChain(MaterializationResponsibility &R, SymbolAliasMap &Request,
                      SymbolNameSet &Failed, const SymbolNameSet &Chain,
                      Error Err) {
  for (auto &Name : Chain) {
    Request.erase(Name);
    Failed.insert(Name);
  }

  auto FailedR = R.delegate(Chain);
  if (!FailedR) {
    if (Err)
      R.getExecutionSession().reportError(std::move(Err));
    reportAndFail(R, FailedR.takeError());
    return false;
  }

  if (Err)
    reportAndFail(**FailedR, std::move(Err));
  else
    (*FailedR)->failMaterialization();
  return true;
}

/// Collapse chains of aliases in the request, so that each alias refers
/// directly to the first aliasee that isn't one of this unit's aliases. E.g.
/// (A -> B, B -> C) becomes (A -> C, B -> C).
///
/// This is used when materializing aliases within a JITDylib: the aliases in
/// the request are being materialized, so we can't look them up (the lookup
/// would wait on its own materialization). Any unrequested alias that a chain
/// passes through is added to the request, since we're responsible for it
/// anyway. Each link in a chain is checked, before the walk follows it, as a
/// lookup of the intermediate alias would be.
///
/// Aliases whose chain contains a link that fails those checks, or that lie on
/// or lead into a cycle, are delegated to a new MaterializationResponsibility
/// and failed. A walk stops at the first link that fails its checks, so a rule
/// violation is reported in preference to any cycle beyond it (fixing the
/// violation may also remove the cycle).
///
/// Each alias is walked through at most once before it's collapsed or failed,
/// and a walk stops at the first collapsed or failed alias that it reaches, so
/// the cost is linear in the number of aliases.
///
/// Returns false if R had to be failed.
static bool collapseAliasChains(MaterializationResponsibility &R,
                                SymbolAliasMap &Request,
                                SymbolAliasMap &Unrequested,
                                JITDylibLookupFlags SourceJDLookupFlags) {

  SymbolNameSet Failed;
  std::vector<SymbolStringPtr> Heads;
  for (auto &[Alias, AliasInfo] : Request)
    Heads.push_back(Alias);

  for (auto &Alias : Heads) {

    // Skip aliases that failed as part of an earlier chain.
    if (!Request.count(Alias))
      continue;

    // The aliases on the chain before CurAlias. These are the aliases that
    // need to be rewritten if the chain is collapsed: CurAlias already refers
    // to the next aliasee. (This set stays empty, and doesn't allocate, unless
    // the chain continues past the head.)
    auto CurAlias = Alias;
    SymbolNameSet ChainElems;

    while (true) {
      auto &CurAliasInfo = Request.find(CurAlias)->second;
      auto Aliasee = CurAliasInfo.Aliasee;

      // Find the next alias in the chain: either one that's already in the
      // request, or one of this unit's unrequested aliases. If there isn't
      // one (and the aliasee isn't an alias that has already failed) then
      // we've reached the end of the chain, so collapse it.
      auto I = Request.find(Aliasee);
      auto U =
          I == Request.end() ? Unrequested.find(Aliasee) : Unrequested.end();
      if (I == Request.end() && U == Unrequested.end() &&
          !Failed.count(Aliasee)) {
        for (auto &Name : ChainElems)
          Request.find(Name)->second.Aliasee = Aliasee;
        break;
      }

      ChainElems.insert(CurAlias);

      // If the chain reaches an alias that has already failed then fail this
      // chain too. (The error was reported when that alias failed.)
      if (Failed.count(Aliasee)) {
        if (!failChain(R, Request, Failed, ChainElems, Error::success()))
          return false;
        break;
      }

      // Check for cycles that would deadlock this lookup.
      if (ChainElems.count(Aliasee)) {
        if (!failChain(R, Request, Failed, ChainElems,
                       makeCycleError(Request, Aliasee)))
          return false;
        break;
      }

      auto &NextAliasInfo = I != Request.end() ? I->second : U->second;
      if (!isValidLink(CurAliasInfo, NextAliasInfo, SourceJDLookupFlags)) {
        if (!failChain(R, Request, Failed, ChainElems,
                       make_error<SymbolsNotFound>(
                           R.getExecutionSession().getSymbolStringPool(),
                           SymbolNameVector({Aliasee}))))
          return false;
        break;
      }

      // Add an unrequested alias to the request.
      if (U != Unrequested.end()) {
        Request[Aliasee] = std::move(U->second);
        Unrequested.erase(U);
      }

      CurAlias = Aliasee;
    }
  }

  return true;
}

/// Build the request for a ReexportsMaterializationUnit: the aliases to
/// materialize for R, each referring directly to the aliasee to look up.
/// Aliases in this unit that aren't part of the request are returned to the
/// JITDylib. If R has to be failed entirely then an empty request is returned.
static SymbolAliasMap buildRequest(MaterializationResponsibility &R,
                                   SymbolAliasMap &Aliases, JITDylib *SourceJD,
                                   JITDylibLookupFlags SourceJDLookupFlags) {
  SymbolAliasMap Request;
  for (auto &Name : R.getRequestedSymbols()) {
    auto I = Aliases.find(Name);
    assert(I != Aliases.end() && "Symbol not found in aliases map?");
    Request[Name] = std::move(I->second);
    Aliases.erase(I);
  }

  // If the aliases are defined in their source JITDylib then they may refer
  // to one another.
  if (!SourceJD || SourceJD == &R.getTargetJITDylib())
    if (!collapseAliasChains(R, Request, Aliases, SourceJDLookupFlags))
      return {};

  // Return any aliases that aren't part of the request to the JITDylib.
  // replace can only fail if the resource tracker is defunct, in which case
  // there's nothing left to materialize.
  if (!Aliases.empty()) {
    if (auto Err = R.replace(std::make_unique<ReexportsMaterializationUnit>(
            SourceJD, SourceJDLookupFlags, std::move(Aliases)))) {
      reportAndFail(R, std::move(Err));
      return {};
    }
  }

  return Request;
}

void ReexportsMaterializationUnit::materialize(
    std::unique_ptr<MaterializationResponsibility> R) {

  auto &ES = R->getTargetJITDylib().getExecutionSession();
  JITDylib &TgtJD = R->getTargetJITDylib();
  JITDylib &SrcJD = SourceJD ? *SourceJD : TgtJD;

  auto Request = buildRequest(*R, Aliases, SourceJD, SourceJDLookupFlags);
  if (Request.empty())
    return;

  LLVM_DEBUG({
    ES.runSessionLocked([&]() {
      dbgs() << "materializing reexports: target = " << TgtJD.getName()
             << ", source = " << SrcJD.getName() << " " << Request << "\n";
    });
  });

  // Look up each aliasee as a required symbol unless every alias of it is
  // materialization-side-effects-only.
  DenseMap<SymbolStringPtr, SymbolLookupFlags> LookupFlags;
  for (auto &[Alias, AliasInfo] : Request) {
    auto Flags = AliasInfo.AliasFlags.hasMaterializationSideEffectsOnly()
                     ? SymbolLookupFlags::WeaklyReferencedSymbol
                     : SymbolLookupFlags::RequiredSymbol;
    auto [I, Inserted] = LookupFlags.try_emplace(AliasInfo.Aliasee, Flags);
    if (!Inserted && Flags == SymbolLookupFlags::RequiredSymbol)
      I->second = Flags;
  }
  SymbolLookupSet LookupSet;
  for (auto &[Name, Flags] : LookupFlags)
    LookupSet.add(Name, Flags);

  struct MaterializationState {
    std::unique_ptr<MaterializationResponsibility> R;
    SymbolAliasMap Aliases;
    std::vector<SymbolDependenceGroup> SDGs;
  };
  auto S = std::make_shared<MaterializationState>(
      MaterializationState{std::move(R), std::move(Request), {}});

  auto RegisterDependencies = [S, SrcJD =
                                      &SrcJD](const SymbolDependenceMap &Deps) {
    // If there were no materializing symbols, just bail out.
    if (Deps.empty())
      return;

    // Otherwise the only deps should be on SrcJD.
    assert(Deps.size() == 1 && Deps.count(SrcJD) &&
           "Unexpected dependencies for reexports");
    auto &SrcJDDeps = Deps.find(SrcJD)->second;

    // Each alias depends on the aliasee that it resolves to.
    DenseMap<SymbolStringPtr, SymbolNameSet> Dependents;
    for (auto &[Alias, AliasInfo] : S->Aliases)
      if (SrcJDDeps.count(AliasInfo.Aliasee))
        Dependents[AliasInfo.Aliasee].insert(Alias);
    for (auto &[Aliasee, Aliases] : Dependents)
      S->SDGs.push_back({std::move(Aliases), {{SrcJD, {Aliasee}}}});
  };

  auto OnComplete = [S](Expected<SymbolMap> Result) {
    if (!Result) {
      reportAndFail(*S->R, Result.takeError());
      return;
    }

    SymbolMap ResolutionMap;
    for (auto &[Alias, AliasInfo] : S->Aliases) {
      // Don't try to resolve materialization-side-effects-only symbols.
      if (AliasInfo.AliasFlags.hasMaterializationSideEffectsOnly())
        continue;
      auto I = Result->find(AliasInfo.Aliasee);
      assert(I != Result->end() && "Result map missing entry?");
      ResolutionMap[Alias] = {I->second.getAddress(), AliasInfo.AliasFlags};
    }

    if (auto Err = S->R->notifyResolved(ResolutionMap)) {
      reportAndFail(*S->R, std::move(Err));
      return;
    }
    if (auto Err = S->R->notifyEmitted(S->SDGs))
      reportAndFail(*S->R, std::move(Err));
  };

  ES.lookup(LookupKind::Static, {{&SrcJD, SourceJDLookupFlags}},
            std::move(LookupSet), SymbolState::Resolved, std::move(OnComplete),
            std::move(RegisterDependencies));
}

void ReexportsMaterializationUnit::discard(const JITDylib &JD,
                                           const SymbolStringPtr &Name) {
  assert(Aliases.count(Name) &&
         "Symbol not covered by this MaterializationUnit");
  Aliases.erase(Name);
}

MaterializationUnit::Interface
ReexportsMaterializationUnit::extractFlags(const SymbolAliasMap &Aliases) {
  SymbolFlagsMap SymbolFlags;
  for (auto &KV : Aliases)
    SymbolFlags[KV.first] = KV.second.AliasFlags;

  return MaterializationUnit::Interface(std::move(SymbolFlags), nullptr);
}

Expected<SymbolAliasMap>
buildSimpleReexportsAliasMap(JITDylib &SourceJD, const SymbolNameSet &Symbols) {
  auto Flags = SourceJD.getExecutionSession().lookupFlags(
      LookupKind::Static, {{&SourceJD, JITDylibLookupFlags::MatchAllSymbols}},
      SymbolLookupSet(std::move(Symbols)));

  if (!Flags)
    return Flags.takeError();

  SymbolAliasMap Result;
  for (auto &Name : Symbols) {
    assert(Flags->count(Name) && "Missing entry in flags map");
    Result[Name] = SymbolAliasMapEntry(Name, (*Flags)[Name]);
  }

  return Result;
}

ReexportsGenerator::ReexportsGenerator(JITDylib &SourceJD,
                                       JITDylibLookupFlags SourceJDLookupFlags,
                                       SymbolPredicate Allow)
    : SourceJD(SourceJD), SourceJDLookupFlags(SourceJDLookupFlags),
      Allow(std::move(Allow)) {}

Error ReexportsGenerator::tryToGenerate(LookupState &LS, LookupKind K,
                                        JITDylib &JD,
                                        JITDylibLookupFlags JDLookupFlags,
                                        const SymbolLookupSet &LookupSet) {
  assert(&JD != &SourceJD && "Cannot re-export from the same dylib");

  // Use lookupFlags to find the subset of symbols that match our lookup.
  // Symbols are looked up weakly: we should only generate definitions for
  // symbols that SourceJD defines, and leave any others for the rest of the
  // search order. Symbols rejected by the Allow predicate are filtered out
  // up-front so that they're never looked up in SourceJD (where they could
  // trigger SourceJD's own generators).
  SymbolLookupSet SourceLookupSet;
  for (auto &[Name, SymLookupFlags] : LookupSet)
    if (!Allow || Allow(Name))
      SourceLookupSet.add(Name, SymbolLookupFlags::WeaklyReferencedSymbol);

  if (SourceLookupSet.empty())
    return Error::success();

  // Probe SourceJD using the narrower of two scopes: the scope of the current
  // lookup (JDLookupFlags), and the scope that the generated re-exports will
  // use to look up their aliasees (SourceJDLookupFlags). A symbol outside the
  // latter couldn't be materialized. A symbol outside the former couldn't be
  // matched by this lookup, and we don't want to trigger materialization for
  // them unnecessarily.
  auto SourceProbeFlags =
      (JDLookupFlags == JITDylibLookupFlags::MatchAllSymbols &&
       SourceJDLookupFlags == JITDylibLookupFlags::MatchAllSymbols)
          ? JITDylibLookupFlags::MatchAllSymbols
          : JITDylibLookupFlags::MatchExportedSymbolsOnly;

  auto Flags = JD.getExecutionSession().lookupFlags(
      K, {{&SourceJD, SourceProbeFlags}}, std::move(SourceLookupSet));
  if (!Flags)
    return Flags.takeError();

  // Create an alias map.
  orc::SymbolAliasMap AliasMap;
  for (auto &[Name, SymFlags] : *Flags)
    AliasMap[Name] = SymbolAliasMapEntry(Name, SymFlags);

  if (AliasMap.empty())
    return Error::success();

  // Define the re-exports.
  return JD.define(reexports(SourceJD, AliasMap, SourceJDLookupFlags));
}

} // namespace llvm::orc
