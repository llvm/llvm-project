//===- LoanPropagation.cpp - Loan Propagation Analysis ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include <algorithm>
#include <cassert>
#include <memory>
#include <optional>

#include "Dataflow.h"
#include "clang/AST/Decl.h"
#include "clang/AST/Expr.h"
#include "clang/Analysis/Analyses/LifetimeSafety/Facts.h"
#include "clang/Analysis/Analyses/LifetimeSafety/LoanPropagation.h"
#include "clang/Analysis/Analyses/LifetimeSafety/Loans.h"
#include "clang/Analysis/Analyses/LifetimeSafety/Origins.h"
#include "clang/Analysis/Analyses/LifetimeSafety/Utils.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Analysis/CFG.h"
#include "clang/Basic/LLVM.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/ImmutableList.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

namespace clang::lifetimes::internal {

namespace {

/// Represents the dataflow lattice for loan propagation.
///
/// This lattice tracks which loans each origin may hold at a given program
/// point.The lattice has a finite height: An origin's loan set is bounded by
/// the total number of loans in the function.
struct Lattice {
  /// The map from an origin to the set of loans it contains.
  /// Origins that appear in multiple blocks. Participates in join operations.
  OriginLoanMap PersistentOrigins = OriginLoanMap(nullptr);
  /// Origins confined to a single block. Discarded at block boundaries.
  OriginLoanMap BlockLocalOrigins = OriginLoanMap(nullptr);

  explicit Lattice(const OriginLoanMap &Persistent,
                   const OriginLoanMap &BlockLocal)
      : PersistentOrigins(Persistent), BlockLocalOrigins(BlockLocal) {}
  Lattice() = default;

  bool operator==(const Lattice &Other) const {
    return PersistentOrigins == Other.PersistentOrigins &&
           BlockLocalOrigins == Other.BlockLocalOrigins;
  }
  bool operator!=(const Lattice &Other) const { return !(*this == Other); }

  void dump(llvm::raw_ostream &OS) const {
    OS << "LoanPropagationLattice State:\n";
    OS << " Persistent Origins:\n";
    if (PersistentOrigins.isEmpty())
      OS << "  <empty>\n";
    for (const auto &Entry : PersistentOrigins) {
      if (Entry.second.isEmpty())
        OS << "  Origin " << Entry.first << " contains no loans\n";
      for (const LoanID &LID : Entry.second)
        OS << "  Origin " << Entry.first << " contains Loan " << LID << "\n";
    }
    OS << " Block-Local Origins:\n";
    if (BlockLocalOrigins.isEmpty())
      OS << "  <empty>\n";
    for (const auto &Entry : BlockLocalOrigins) {
      if (Entry.second.isEmpty())
        OS << "  Origin " << Entry.first << " contains no loans\n";
      for (const LoanID &LID : Entry.second)
        OS << "  Origin " << Entry.first << " contains Loan " << LID << "\n";
    }
  }
};

class AnalysisImpl
    : public DataflowAnalysis<AnalysisImpl, Lattice, Direction::Forward> {
public:
  AnalysisImpl(const CFG &C, AnalysisDeclContext &AC, FactManager &F,
               OriginLoanMap::Factory &OriginLoanMapFactory,
               LoanSet::Factory &LoanSetFactory)
      : DataflowAnalysis(C, AC, F), OriginLoanMapFactory(OriginLoanMapFactory),
        LoanSetFactory(LoanSetFactory),
        PersistentOrigins(F.getPersistentOrigins()) {}

  using Base::transfer;

  StringRef getAnalysisName() const { return "LoanPropagation"; }

  Lattice getInitialState() { return Lattice{}; }

  /// Merges two lattices by taking the union of loans for each origin.
  Lattice join(Lattice A, Lattice B) {
    assert(A.BlockLocalOrigins.isEmpty() && B.BlockLocalOrigins.isEmpty() &&
           "block-local origins must not reach a block boundary");
    OriginLoanMap JoinedOrigins = utils::join(
        A.PersistentOrigins, B.PersistentOrigins, OriginLoanMapFactory,
        [&](const LoanSet *S1, const LoanSet *S2) {
          assert((S1 || S2) && "unexpectedly merging 2 empty sets");
          if (!S1)
            return *S2;
          if (!S2)
            return *S1;
          return utils::join(*S1, *S2, LoanSetFactory);
        },
        // Asymmetric join is a performance win. For origins present only on one
        // branch, the loan set can be carried over as-is.
        utils::JoinKind::Asymmetric);
    return Lattice(JoinedOrigins, OriginLoanMapFactory.getEmptyMap());
  }

  /// Block-local origins are not referenced outside the block that computed
  /// them, so they are dropped here rather than propagated to adjacent blocks.
  /// Dropping them at the boundary (instead of in `join`) also covers edges
  /// where `join` is never called, such as blocks with a single predecessor.
  Lattice transferAtBlockExit(Lattice L) {
    return Lattice(L.PersistentOrigins, OriginLoanMapFactory.getEmptyMap());
  }

  /// A new loan is issued to the origin. Old loans are erased.
  Lattice transfer(Lattice In, const IssueFact &F) {
    OriginID OID = F.getOriginID();
    LoanID LID = F.getLoanID();
    LoanSet NewLoans = LoanSetFactory.add(LoanSetFactory.getEmptySet(), LID);
    return setLoans(In, OID, NewLoans);
  }

  /// A flow from source to destination. If `KillDest` is true, this replaces
  /// the destination's loans with the source's. Otherwise, the source's loans
  /// are merged into the destination's.
  Lattice transfer(Lattice In, const OriginFlowFact &F) {
    OriginID DestOID = F.getDestOriginID();
    OriginID SrcOID = F.getSrcOriginID();

    LoanSet DestLoans =
        F.getKillDest() ? LoanSetFactory.getEmptySet() : getLoans(In, DestOID);
    LoanSet SrcLoans = getLoans(In, SrcOID);
    LoanSet MergedLoans = utils::join(DestLoans, SrcLoans, LoanSetFactory);

    return setLoans(In, DestOID, MergedLoans);
  }

  Lattice transfer(Lattice In, const KillOriginFact &F) {
    return setLoans(In, F.getKilledOrigin(), LoanSetFactory.getEmptySet());
  }

  /// Adds the stored value to the loans of each variable the left-hand side
  /// may name, as a flow on each path would.
  Lattice transfer(Lattice In, const DynamicStoreFact &F) {
    Lattice Out = In;
    for (const OriginList *Target :
         resolveDynamicStore(F, getLoans(In, F.getDestStorageOrigin())))
      forEachOriginPair(
          Target, F.getSrcOrigins(), [&](OriginID DestOID, OriginID SrcOID) {
            Out = setLoans(Out, DestOID,
                           utils::join(getLoans(Out, DestOID),
                                       getLoans(In, SrcOID), LoanSetFactory));
          });
    return Out;
  }

  Lattice transfer(Lattice In, const ExpireFact &F) {
    if (auto OID = F.getOriginID())
      return setLoans(In, *OID, LoanSetFactory.getEmptySet());
    return In;
  }

  LoanSet getLoans(OriginID OID, ProgramPoint P) const {
    return getLoans(getState(P), OID);
  }

  /// A store only writes the origins of variables, never the origin naming its
  /// storage, so the state after \p F still holds the loans of its left-hand
  /// side from before it.
  llvm::SmallVector<const OriginList *, 2>
  getDynamicStoreTargets(const DynamicStoreFact &F) const {
    return resolveDynamicStore(F, getLoans(F.getDestStorageOrigin(), &F));
  }

  llvm::SmallVector<OriginID> buildOriginFlowChain(ProgramPoint StartPoint,
                                                   const OriginID StartOID,
                                                   const LoanID TargetLoan,
                                                   const CFG *Cfg) const {
    assert(getLoans(StartOID, StartPoint).contains(TargetLoan) &&
           "TargetLoan must be present in the StartOID at the StartPoint");

    // Locate the CFG block containing the StartPoint
    const CFGBlock *EndBlock = nullptr;
    size_t BlockID = FactMgr.getBlockID(StartPoint);
    for (const CFGBlock *Block : *Cfg)
      if (Block->getBlockID() == BlockID) {
        EndBlock = Block;
        break;
      }

    // Set up DFS traversal state
    // SearchState tracks which block we're in and which origin we're tracing
    // Each DFSNode maintains its own OriginFlowChain.
    using SearchState = std::pair<const CFGBlock *, OriginID>;
    struct DFSNode {
      SearchState CurrState;
      llvm::ImmutableList<OriginID> OriginFlowChain;
    };

    llvm::SmallVector<DFSNode> PendingStates;
    llvm::SmallSet<SearchState, 16> VistedStates;
    llvm::ImmutableList<OriginID>::Factory OriginFlowChainFactory;
    PendingStates.push_back(
        {{EndBlock, StartOID}, OriginFlowChainFactory.getEmptyList()});

    // The loans held at StartPoint cannot come from later flows, so the first
    // scan starts there. A loop may lead back to StartPoint's block; that visit
    // is its previous iteration, which ran entirely before StartPoint, so scan
    // the whole block.
    ProgramPoint ScanFrom = StartPoint;

    // DFS loop to trace loan backwards through CFG
    while (!PendingStates.empty()) {
      DFSNode CurrNode = PendingStates.pop_back_val();
      auto [CurrBlock, CurrOID] = CurrNode.CurrState;

      // Trace origins within the current block
      const auto [BuildResult, Complete] =
          buildOriginFlowChain(CurrBlock, CurrOID, TargetLoan, ScanFrom);
      ScanFrom = nullptr;
      if (!BuildResult.empty()) {
        for (OriginID OID : BuildResult)
          CurrNode.OriginFlowChain =
              OriginFlowChainFactory.add(OID, CurrNode.OriginFlowChain);
        CurrOID = BuildResult.back();
      }

      // If we found the IssueFact, we're done
      if (Complete) {
        llvm::SmallVector<OriginID> Result(CurrNode.OriginFlowChain.begin(),
                                           CurrNode.OriginFlowChain.end());
        std::reverse(Result.begin(), Result.end());
        return Result;
      }

      // Only explore predecessor blocks where the target loan is present in the
      // current origin.
      for (const CFGBlock *PredBlock : CurrBlock->preds()) {
        if (!PredBlock)
          continue;
        SearchState NextState = {PredBlock, CurrOID};
        if (getLoans(getOutState(PredBlock), CurrOID).contains(TargetLoan) &&
            VistedStates.insert(NextState).second)
          PendingStates.push_back({NextState, CurrNode.OriginFlowChain});
      }
    }

    llvm_unreachable("Could not reconstruct origin flow. Search finished "
                     "without reaching IssueFact");
  }

  llvm::SmallVector<OriginID> buildOriginFlowChain(const UseFact *UF,
                                                   const LoanID TargetLoan,
                                                   const CFG *Cfg) const {
    for (const OriginList *Cur = UF->getUsedOrigins(); Cur;
         Cur = Cur->peelOuterOrigin())
      if (getLoans(Cur->getOuterOriginID(), UF).contains(TargetLoan))
        return dropLeadingLoads(
            Cur->getOuterOriginID(),
            buildOriginFlowChain(UF, Cur->getOuterOriginID(), TargetLoan, Cfg));

    return {};
  }

  llvm::SmallVector<OriginID> buildOriginFlowChain(const OriginEscapesFact *OEF,
                                                   const LoanID TargetLoan,
                                                   const CFG *Cfg) const {
    OriginID OID = OEF->getEscapedOriginID();
    if (!getLoans(OID, OEF).contains(TargetLoan))
      return {};
    return dropLeadingLoads(OID,
                            buildOriginFlowChain(OEF, OID, TargetLoan, Cfg));
  }

private:
  /// An expression's origin only receives loans from its subexpressions, so
  /// until the chain reaches a declaration it is inside the expression the
  /// chain starts from. Casts there just load its variable, so drop them.
  llvm::SmallVector<OriginID>
  dropLeadingLoads(OriginID StartOID, llvm::SmallVector<OriginID> Chain) const {
    const OriginManager &OM = FactMgr.getOriginMgr();
    // When the chain starts from a declaration, e.g. field `p_` read by a
    // member call, the leading casts come from the write that stored the loan
    // in it, such as `p` loaded in `p_ = p`. They name the alias, so keep them.
    if (!OM.getOrigin(StartOID).getExpr())
      return Chain;
    auto FirstDecl = llvm::find_if(
        Chain, [&](OriginID OID) { return !OM.getOrigin(OID).getExpr(); });
    Chain.erase(std::remove_if(Chain.begin(), FirstDecl,
                               [&](OriginID OID) {
                                 return isa<ImplicitCastExpr>(
                                     OM.getOrigin(OID).getExpr());
                               }),
                FirstDecl);
    return Chain;
  }

  /// Returns true if the origin is persistent (referenced in multiple blocks).
  bool isPersistent(OriginID OID) const {
    return PersistentOrigins.test(OID.Value);
  }

  Lattice setLoans(Lattice L, OriginID OID, LoanSet Loans) {
    OriginLoanMap &Map =
        isPersistent(OID) ? L.PersistentOrigins : L.BlockLocalOrigins;
    // An origin that is not in the map has no loans, so do not store those.
    Map = Loans.isEmpty() ? OriginLoanMapFactory.remove(Map, OID)
                          : OriginLoanMapFactory.add(Map, OID, Loans);
    return L;
  }

  LoanSet getLoans(Lattice L, OriginID OID) const {
    const OriginLoanMap *Map =
        isPersistent(OID) ? &L.PersistentOrigins : &L.BlockLocalOrigins;
    if (auto *Loans = Map->lookup(OID))
      return *Loans;
    return LoanSetFactory.getEmptySet();
  }

  /// Builds the chain of origins through which a loan has propagated.
  ///
  /// This procedure operates strictly within a single Block. Starting from
  /// \p ScanFrom, or from the last fact of the Block if it is null, it traces
  /// backwards through OriginFlowFacts and DynamicStoreFacts to identify the
  /// sequence of origins through which the loan flowed.
  ///
  /// Returns (chain, true) if the target loan origin is found during the
  /// traversal, otherwise returns (chain, false).
  std::pair<llvm::SmallVector<OriginID>, bool>
  buildOriginFlowChain(const CFGBlock *Block, const OriginID StartOID,
                       const LoanID TargetLoan, ProgramPoint ScanFrom) const {
    OriginID CurrOID = StartOID;
    llvm::SmallVector<OriginID> OriginFlowChain;

    auto Facts = llvm::reverse(FactMgr.getFacts(Block));
    auto Begin = Facts.begin();
    if (ScanFrom) {
      Begin = llvm::find(Facts, ScanFrom);
      assert(Begin != Facts.end() && "ScanFrom must be in Block");
    }
    for (const Fact *F : llvm::make_range(Begin, Facts.end())) {
      if (const auto *IF = F->getAs<IssueFact>())
        if (IF->getLoanID() == TargetLoan && IF->getOriginID() == CurrOID)
          return {OriginFlowChain, true};

      // The origin whose loans flowed into CurrOID at F, if any.
      std::optional<OriginID> SrcOID;
      if (const auto *OFF = F->getAs<OriginFlowFact>()) {
        if (OFF->getDestOriginID() == CurrOID)
          SrcOID = OFF->getSrcOriginID();
      } else if (const auto *DSF = F->getAs<DynamicStoreFact>()) {
        for (const OriginList *Target : getDynamicStoreTargets(*DSF))
          forEachOriginPair(Target, DSF->getSrcOrigins(),
                            [&](OriginID D, OriginID S) {
                              if (D == CurrOID)
                                SrcOID = S;
                            });
      }
      if (!SrcOID || !getLoans(*SrcOID, F).contains(TargetLoan))
        continue;

      OriginFlowChain.push_back(*SrcOID);
      CurrOID = *SrcOID;
    }

    return {OriginFlowChain, false};
  }

  /// Returns the origins of the variables \p F may write, named by
  /// \p DestLoans, the loans of the lvalue it writes. A store into anything
  /// other than a whole variable (a field, a temporary, the heap, a parameter's
  /// pointee) is not modeled.
  llvm::SmallVector<const OriginList *, 2>
  resolveDynamicStore(const DynamicStoreFact &F,
                      const LoanSet &DestLoans) const {
    llvm::SmallVector<const OriginList *, 2> Targets;
    for (LoanID LID : DestLoans) {
      const ValueDecl *VD = F.getWrittenVariable(
          FactMgr.getLoanMgr().getLoan(LID)->getAccessPath());
      if (!VD)
        continue;
      if (const OriginList *Target = FactMgr.getOriginMgr().getList(VD);
          Target && !llvm::is_contained(Targets, Target))
        Targets.push_back(Target);
    }
    return Targets;
  }

  OriginLoanMap::Factory &OriginLoanMapFactory;
  LoanSet::Factory &LoanSetFactory;
  /// Origins referenced from more than one basic block; see
  /// `FactManager::getPersistentOrigins`.
  const llvm::BitVector &PersistentOrigins;
};
} // namespace

class LoanPropagationAnalysis::Impl final : public AnalysisImpl {
  using AnalysisImpl::AnalysisImpl;
};

LoanPropagationAnalysis::LoanPropagationAnalysis(
    const CFG &C, AnalysisDeclContext &AC, FactManager &F,
    OriginLoanMap::Factory &OriginLoanMapFactory,
    LoanSet::Factory &LoanSetFactory)
    : PImpl(std::make_unique<Impl>(C, AC, F, OriginLoanMapFactory,
                                   LoanSetFactory)) {
  PImpl->run();
}

LoanPropagationAnalysis::~LoanPropagationAnalysis() = default;

LoanSet LoanPropagationAnalysis::getLoans(OriginID OID, ProgramPoint P) const {
  return PImpl->getLoans(OID, P);
}

llvm::SmallVector<const OriginList *, 2>
LoanPropagationAnalysis::getDynamicStoreTargets(
    const DynamicStoreFact &F) const {
  return PImpl->getDynamicStoreTargets(F);
}

llvm::SmallVector<OriginID> LoanPropagationAnalysis::buildOriginFlowChain(
    ProgramPoint StartPoint, const OriginID StartOID, const LoanID TargetLoan,
    const CFG *Cfg) const {
  return PImpl->buildOriginFlowChain(StartPoint, StartOID, TargetLoan, Cfg);
}

llvm::SmallVector<OriginID> LoanPropagationAnalysis::buildOriginFlowChain(
    const Fact *F, const LoanID TargetLoan, const CFG *Cfg) const {
  if (const auto *UF = llvm::dyn_cast<UseFact>(F))
    return PImpl->buildOriginFlowChain(UF, TargetLoan, Cfg);
  if (const auto *OEF = llvm::dyn_cast<OriginEscapesFact>(F))
    return PImpl->buildOriginFlowChain(OEF, TargetLoan, Cfg);
  llvm_unreachable("Unhandled Fact type");
}
} // namespace clang::lifetimes::internal
