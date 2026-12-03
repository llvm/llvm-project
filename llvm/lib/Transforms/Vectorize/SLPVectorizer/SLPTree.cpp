//===- SLPTree.cpp - SLP Vectorizer tree builder --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Out-of-line definitions of the larger BoUpSLP members declared in
// SLPTree.h.
//
//===----------------------------------------------------------------------===//

#include "SLPTree.h"
#include "llvm/IR/PatternMatch.h"
#include <set>

using namespace llvm;
using namespace llvm::PatternMatch;
using namespace slpvectorizer;

#define DEBUG_TYPE "SLP"

int BoUpSLP::LookAheadHeuristics::getShallowScore(
    Value *V1, Value *V2, Instruction *U1, Instruction *U2,
    ArrayRef<Value *> MainAltOps) const {
  if (!isValidElementType(V1->getType(), R.Opts.slp_revec) ||
      !isValidElementType(V2->getType(), R.Opts.slp_revec))
    return LookAheadHeuristics::ScoreFail;

  if (V1 == V2) {
    if (isa<LoadInst>(V1)) {
      // Retruns true if the users of V1 and V2 won't need to be extracted.
      auto AllUsersAreInternal = [U1, U2, this](Value *V1, Value *V2) {
        // Bail out if we have too many uses to save compilation time.
        if (V1->hasNUsesOrMore(UsesLimit) || V2->hasNUsesOrMore(UsesLimit))
          return false;

        auto AllUsersVectorized = [U1, U2, this](Value *V) {
          return llvm::all_of(V->users(), [U1, U2, this](Value *U) {
            return U == U1 || U == U2 || R.isVectorized(U);
          });
        };
        return AllUsersVectorized(V1) && AllUsersVectorized(V2);
      };
      // A broadcast of a load can be cheaper on some targets.
      if (R.TTI->isLegalBroadcastLoad(V1->getType(),
                                      ElementCount::getFixed(NumLanes)) &&
          ((int)V1->getNumUses() == NumLanes || AllUsersAreInternal(V1, V2)))
        return LookAheadHeuristics::ScoreSplatLoads;
    }
    if (isa<UndefValue>(V1))
      return LookAheadHeuristics::ScoreUndef;
    if (isConstant(V1))
      return LookAheadHeuristics::ScoreSameConstants;
    return LookAheadHeuristics::ScoreSplat;
  }

  auto CheckSameEntryOrFail = [&]() {
    if (ArrayRef<TreeEntry *> TEs1 = R.getTreeEntries(V1); !TEs1.empty()) {
      SmallPtrSet<TreeEntry *, 4> Set(llvm::from_range, TEs1);
      if (ArrayRef<TreeEntry *> TEs2 = R.getTreeEntries(V2);
          !TEs2.empty() &&
          any_of(TEs2, [&](TreeEntry *E) { return Set.contains(E); }))
        return LookAheadHeuristics::ScoreSplatLoads;
    }
    return LookAheadHeuristics::ScoreFail;
  };

  auto *LI1 = dyn_cast<LoadInst>(V1);
  auto *LI2 = dyn_cast<LoadInst>(V2);
  if (LI1 && LI2) {
    if (LI1->getParent() != LI2->getParent() || !LI1->isSimple() ||
        !LI2->isSimple())
      return CheckSameEntryOrFail();

    std::optional<int64_t> Dist = R.getPointersDiff(
        LI1->getType(), LI1->getPointerOperand(), LI2->getType(),
        LI2->getPointerOperand(), DL, SE, /*StrictCheck=*/true);
    if (!Dist || *Dist == 0) {
      if (getUnderlyingObject(LI1->getPointerOperand()) ==
              getUnderlyingObject(LI2->getPointerOperand()) &&
          R.TTI->isLegalMaskedGather(getWidenedType(LI1->getType(), NumLanes),
                                     LI1->getAlign()))
        return LookAheadHeuristics::ScoreMaskedGatherCandidate;
      return CheckSameEntryOrFail();
    }
    // The distance is too large - still may be profitable to use masked
    // loads/gathers.
    if (std::abs(*Dist) > NumLanes / 2)
      return LookAheadHeuristics::ScoreMaskedGatherCandidate;
    // This still will detect consecutive loads, but we might have "holes"
    // in some cases. It is ok for non-power-2 vectorization and may produce
    // better results. It should not affect current vectorization.
    return (*Dist > 0) ? LookAheadHeuristics::ScoreConsecutiveLoads
                       : LookAheadHeuristics::ScoreReversedLoads;
  }

  auto *C1 = dyn_cast<Constant>(V1);
  auto *C2 = dyn_cast<Constant>(V2);
  if (C1 && C2)
    return LookAheadHeuristics::ScoreConstants;

  // Consider constants and buildvector compatible.
  if ((C1 && isa<InsertElementInst>(V2)) || (C2 && isa<InsertElementInst>(V1)))
    return LookAheadHeuristics::ScoreSameOpcode;

  // Extracts from consecutive indexes of the same vector better score as
  // the extracts could be optimized away.
  Value *EV1;
  ConstantInt *Ex1Idx;
  if (match(V1, m_ExtractElt(m_Value(EV1), m_ConstantInt(Ex1Idx)))) {
    // Undefs are always profitable for extractelements.
    // Compiler can easily combine poison and extractelement <non-poison> or
    // undef and extractelement <poison>. But combining undef +
    // extractelement <non-poison-but-may-produce-poison> requires some
    // extra operations.
    if (isa<UndefValue>(V2))
      return (isa<PoisonValue>(V2) || isUndefVector(EV1).all())
                 ? LookAheadHeuristics::ScoreConsecutiveExtracts
                 : LookAheadHeuristics::ScoreSameOpcode;
    Value *EV2 = nullptr;
    ConstantInt *Ex2Idx = nullptr;
    if (match(V2, m_ExtractElt(m_Value(EV2), m_CombineOr(m_ConstantInt(Ex2Idx),
                                                         m_Undef())))) {
      // Undefs are always profitable for extractelements.
      if (!Ex2Idx)
        return LookAheadHeuristics::ScoreConsecutiveExtracts;
      if (isUndefVector(EV2).all() && EV2->getType() == EV1->getType())
        return LookAheadHeuristics::ScoreConsecutiveExtracts;
      if (EV2 == EV1 && isa<FixedVectorType>(EV1->getType())) {
        // Out-of-range indices produce poison, which is as profitable as
        // undefs.
        unsigned NumElts = getNumElements(EV1->getType());
        if (Ex1Idx->uge(NumElts) || Ex2Idx->uge(NumElts))
          return LookAheadHeuristics::ScoreConsecutiveExtracts;
        int Idx1 = Ex1Idx->getZExtValue();
        int Idx2 = Ex2Idx->getZExtValue();
        int Dist = Idx2 - Idx1;
        // The distance is too large - still may be profitable to use
        // shuffles.
        if (std::abs(Dist) == 0)
          return LookAheadHeuristics::ScoreSplat;
        if (std::abs(Dist) > NumLanes / 2)
          return LookAheadHeuristics::ScoreSameOpcode;
        return (Dist > 0) ? LookAheadHeuristics::ScoreConsecutiveExtracts
                          : LookAheadHeuristics::ScoreReversedExtracts;
      }
      return LookAheadHeuristics::ScoreAltOpcodes;
    }
    return CheckSameEntryOrFail();
  }

  auto *I1 = dyn_cast<Instruction>(V1);
  auto *I2 = dyn_cast<Instruction>(V2);
  if (I1 && I2) {
    if (I1->getParent() != I2->getParent())
      return CheckSameEntryOrFail();
    Value *V;
    Value *Cond;
    // ZExt i1 to something must be considered same opcode for select i1
    // cmp, x, y
    // Required to better match the transformation after
    // BoUpSLP::matchesInversedZExtSelect analysis.
    if ((match(I1, m_ZExt(m_Value(V))) &&
         match(I2, m_Select(m_Value(Cond), m_Value(), m_Value())) &&
         V->getType() == Cond->getType()) ||
        (match(I2, m_ZExt(m_Value(V))) &&
         match(I1, m_Select(m_Value(Cond), m_Value(), m_Value())) &&
         V->getType() == Cond->getType()))
      return LookAheadHeuristics::ScoreSameOpcode;
    SmallVector<Value *, 4> Ops(MainAltOps);
    Ops.push_back(I1);
    Ops.push_back(I2);
    InstructionsState S = getSameOpcode(Ops, TLI);
    // Note: Only consider instructions with <= 2 operands to avoid
    // complexity explosion.
    if (S &&
        (S.getMainOp()->getNumOperands() <= 2 || !MainAltOps.empty() ||
         !S.isAltShuffle()) &&
        all_of(make_isa_range<Instruction>(Ops), [&S](Instruction *I) {
          return I->getNumOperands() == S.getMainOp()->getNumOperands() ||
                 (S.getOpcode() == Instruction::ICmp && isa<TruncInst>(I));
        }))
      return S.isAltShuffle() ? LookAheadHeuristics::ScoreAltOpcodes
                              : LookAheadHeuristics::ScoreSameOpcode;
  }

  if (I1 && isa<PoisonValue>(V2))
    return LookAheadHeuristics::ScoreSameOpcode;

  if (isa<UndefValue>(V2))
    return LookAheadHeuristics::ScoreUndef;

  return CheckSameEntryOrFail();
}

std::optional<unsigned>
BoUpSLP::VLOperands::getBestOperand(unsigned OpIdx, int Lane, int LastLane,
                                    ArrayRef<ReorderingMode> ReorderingModes,
                                    ArrayRef<Value *> MainAltOps,
                                    const SmallBitVector &UsedLanes) {
  unsigned NumOperands = getNumOperands();

  // The operand of the previous lane at OpIdx.
  Value *OpLastLane = getData(OpIdx, LastLane).V;

  // Our strategy mode for OpIdx.
  ReorderingMode RMode = ReorderingModes[OpIdx];
  if (RMode == ReorderingMode::Failed)
    return std::nullopt;

  // The linearized opcode of the operand at OpIdx, Lane.
  bool OpIdxAPO = getData(OpIdx, Lane).APO;

  // The best operand index and its score.
  // Sometimes we have more than one option (e.g., Opcode and Undefs), so we
  // are using the score to differentiate between the two.
  struct BestOpData {
    std::optional<unsigned> Idx;
    unsigned Score = 0;
  } BestOp;
  BestOp.Score = BestScoresPerLanes.try_emplace(std::make_pair(OpIdx, Lane), 0)
                     .first->second;
  const unsigned InitScore = BestOp.Score;

  // Track if the operand must be marked as used. If the operand is set to
  // Score 1 explicitly (because of non power-of-2 unique scalars, we may
  // want to reestimate the operands again on the following iterations).
  bool IsUsed = RMode == ReorderingMode::Splat ||
                RMode == ReorderingMode::Constant ||
                RMode == ReorderingMode::Load;
  // An operand, used with the lane root by the same binary users as the
  // operand in the previous lane, is preferred. An operand, matching
  // another column of the previous lane this way, is the last choice. A
  // matching operand of a better rank blocks the worse ranked ones, even if
  // its score does not beat the best score of the previous pass.
  size_t LastKey = getData(OpIdx, LastLane).RootUsersKey;
  auto GetKeyRank = [&](size_t Key) -> unsigned {
    if (Key == 0)
      return 1;
    if (Key == LastKey)
      return 0;
    if (any_of(seq<unsigned>(NumOperands), [&](unsigned Idx) {
          return getData(Idx, LastLane).RootUsersKey == Key;
        }))
      return 2;
    return 1;
  };
  unsigned BestRank = UINT_MAX;
  // Iterate through all unused operands and look for the best.
  for (unsigned Idx = 0; Idx != NumOperands; ++Idx) {
    // Get the operand at Idx and Lane.
    OperandData &OpData = getData(Idx, Lane);
    Value *Op = OpData.V;
    bool OpAPO = OpData.APO;

    // Skip already selected operands.
    if (OpData.IsUsed)
      continue;

    // Skip if we are trying to move the operand to a position with a
    // different opcode in the linearized tree form. This would break the
    // semantics.
    if (OpAPO != OpIdxAPO)
      continue;

    // Look for an operand that matches the current mode.
    switch (RMode) {
    case ReorderingMode::Load:
    case ReorderingMode::Opcode: {
      bool LeftToRight = Lane > LastLane;
      Value *OpLeft = (LeftToRight) ? OpLastLane : Op;
      Value *OpRight = (LeftToRight) ? Op : OpLastLane;
      int Score = getLookAheadScore(OpLeft, OpRight, MainAltOps, Lane, OpIdx,
                                    Idx, IsUsed, UsedLanes);
      if (Score <= 0)
        break;
      unsigned Rank = GetKeyRank(OpData.RootUsersKey);
      if (Rank > BestRank)
        break;
      if (Rank < BestRank) {
        BestRank = Rank;
        BestOp = {std::nullopt, InitScore};
      }
      if (Score > static_cast<int>(BestOp.Score) ||
          (Score == static_cast<int>(BestOp.Score) && Idx == OpIdx)) {
        BestOp.Idx = Idx;
        BestOp.Score = Score;
      }
      break;
    }
    case ReorderingMode::Constant:
      if (isa<Constant>(Op) || (!BestOp.Score && L && L->isLoopInvariant(Op))) {
        BestOp.Idx = Idx;
        if (isa<Constant>(Op))
          BestOp.Score = LookAheadHeuristics::ScoreConstants;
        if (isa<UndefValue>(Op) || !isa<Constant>(Op))
          IsUsed = false;
      }
      break;
    case ReorderingMode::Splat:
      if (Op == OpLastLane || (!BestOp.Score && isa<Constant>(Op))) {
        IsUsed = Op == OpLastLane;
        if (Op == OpLastLane)
          BestOp.Score = LookAheadHeuristics::ScoreSplat;
        BestOp.Idx = Idx;
      }
      break;
    case ReorderingMode::Failed:
      llvm_unreachable("Not expected Failed reordering mode.");
    }
  }

  if (BestOp.Idx) {
    BestScoresPerLanes[std::make_pair(OpIdx, Lane)] = BestOp.Score;
    getData(*BestOp.Idx, Lane).IsUsed = IsUsed;
    return BestOp.Idx;
  }
  // If we could not find a good match return std::nullopt.
  return std::nullopt;
}

void BoUpSLP::VLOperands::reorder() {
  unsigned NumOperands = getNumOperands();
  unsigned NumLanes = getNumLanes();
  // Each operand has its own mode. We are using this mode to help us select
  // the instructions for each lane, so that they match best with the ones
  // we have selected so far.
  SmallVector<ReorderingMode, 2> ReorderingModes(NumOperands);

  // This is a greedy single-pass algorithm. We are going over each lane
  // once and deciding on the best order right away with no back-tracking.
  // However, in order to increase its effectiveness, we start with the lane
  // that has operands that can move the least. For example, given the
  // following lanes:
  //  Lane 0 : A[0] = B[0] + C[0]   // Visited 3rd
  //  Lane 1 : A[1] = C[1] - B[1]   // Visited 1st
  //  Lane 2 : A[2] = B[2] + C[2]   // Visited 2nd
  //  Lane 3 : A[3] = C[3] - B[3]   // Visited 4th
  // we will start at Lane 1, since the operands of the subtraction cannot
  // be reordered. Then we will visit the rest of the lanes in a circular
  // fashion. That is, Lanes 2, then Lane 0, and finally Lane 3.

  // Find the first lane that we will start our search from.
  unsigned FirstLane = getBestLaneToStartReordering();

  // Initialize the modes.
  for (unsigned OpIdx = 0; OpIdx != NumOperands; ++OpIdx) {
    Value *OpLane0 = getValue(OpIdx, FirstLane);
    // Keep track if we have instructions with all the same opcode on one
    // side.
    if (auto *OpILane0 = dyn_cast<Instruction>(OpLane0)) {
      // Check if OpLane0 should be broadcast.
      if (shouldBroadcast(OpLane0, OpIdx, FirstLane) ||
          !canBeVectorized(OpILane0, OpIdx, FirstLane))
        ReorderingModes[OpIdx] = ReorderingMode::Splat;
      else if (isa<LoadInst>(OpILane0))
        ReorderingModes[OpIdx] = ReorderingMode::Load;
      else
        ReorderingModes[OpIdx] = ReorderingMode::Opcode;
    } else if (isa<Constant>(OpLane0)) {
      ReorderingModes[OpIdx] = ReorderingMode::Constant;
    } else if (isa<Argument>(OpLane0)) {
      // Our best hope is a Splat. It may save some cost in some cases.
      ReorderingModes[OpIdx] = ReorderingMode::Splat;
    } else {
      llvm_unreachable("Unexpected value kind.");
    }
  }

  // Check that we don't have same operands. No need to reorder if operands
  // are just perfect diamond or shuffled diamond match. Do not do it only
  // for possible broadcasts.
  auto &&SkipReordering = [this]() {
    SmallPtrSet<Value *, 4> UniqueValues;
    ArrayRef<OperandData> Op0 = OpsVec.front();
    for (const OperandData &Data : Op0)
      UniqueValues.insert(Data.V);
    for (ArrayRef<OperandData> Op :
         ArrayRef(OpsVec).slice(1, getNumOperands() - 1)) {
      if (any_of(Op, [&UniqueValues](const OperandData &Data) {
            return !UniqueValues.contains(Data.V);
          }))
        return false;
    }
    return UniqueValues.size() != 2;
  };

  // If the initial strategy fails for any of the operand indexes, then we
  // perform reordering again in a second pass. This helps avoid assigning
  // high priority to the failed strategy, and should improve reordering for
  // the non-failed operand indexes.
  for (int Pass = 0; Pass != 2; ++Pass) {
    // Check if no need to reorder operands since they're are perfect or
    // shuffled diamond match.
    // Need to do it to avoid extra external use cost counting for
    // shuffled matches, which may cause regressions.
    if (SkipReordering())
      break;
    // Skip the second pass if the first pass did not fail.
    bool StrategyFailed = false;
    // Mark all operand data as free to use.
    clearUsed();
    // We keep the original operand order for the FirstLane, so reorder the
    // rest of the lanes. We are visiting the nodes in a circular fashion,
    // using FirstLane as the center point and increasing the radius
    // distance.
    SmallVector<SmallVector<Value *, 2>> MainAltOps(NumOperands);
    for (unsigned I = 0; I < NumOperands; ++I)
      MainAltOps[I].push_back(getData(I, FirstLane).V);

    SmallBitVector UsedLanes(NumLanes);
    UsedLanes.set(FirstLane);
    for (unsigned Distance = 1; Distance != NumLanes; ++Distance) {
      // Visit the lane on the right and then the lane on the left.
      for (int Direction : {+1, -1}) {
        int Lane = FirstLane + Direction * Distance;
        if (Lane < 0 || Lane >= (int)NumLanes)
          continue;
        UsedLanes.set(Lane);
        int LastLane = Lane - Direction;
        assert(LastLane >= 0 && LastLane < (int)NumLanes && "Out of bounds");
        // Look for a good match for each operand.
        for (unsigned OpIdx = 0; OpIdx != NumOperands; ++OpIdx) {
          // Search for the operand that matches SortedOps[OpIdx][Lane-1].
          std::optional<unsigned> BestIdx =
              getBestOperand(OpIdx, Lane, LastLane, ReorderingModes,
                             MainAltOps[OpIdx], UsedLanes);
          // By not selecting a value, we allow the operands that follow to
          // select a better matching value. We will get a non-null value in
          // the next run of getBestOperand().
          if (BestIdx) {
            // Swap the current operand with the one returned by
            // getBestOperand().
            swap(OpIdx, *BestIdx, Lane);
          } else {
            // Enable the second pass.
            StrategyFailed = true;
          }
          // Try to get the alternate opcode and follow it during analysis.
          if (MainAltOps[OpIdx].size() != 2) {
            OperandData &AltOp = getData(OpIdx, Lane);
            InstructionsState OpS =
                getSameOpcode({MainAltOps[OpIdx].front(), AltOp.V}, TLI);
            if (OpS && OpS.isAltShuffle())
              MainAltOps[OpIdx].push_back(AltOp.V);
          }
        }
      }
    }
    // Skip second pass if the strategy did not fail.
    if (!StrategyFailed)
      break;
  }
}

BoUpSLP::TreeEntry *BoUpSLP::newTreeEntry(ArrayRef<Value *> VL,
                                          TreeEntry::EntryState EntryState,
                                          ScheduleBundle &Bundle,
                                          const InstructionsState &S,
                                          const EdgeInfo &UserTreeIdx,
                                          ArrayRef<int> ReuseShuffleIndices,
                                          ArrayRef<unsigned> ReorderIndices) {
  assert(((!Bundle && (EntryState == TreeEntry::NeedToGather ||
                       EntryState == TreeEntry::SplitVectorize)) ||
          (Bundle && EntryState != TreeEntry::NeedToGather &&
           EntryState != TreeEntry::SplitVectorize)) &&
         "Need to vectorize gather entry?");
  // Gathered loads still gathered? Do not create entry, use the original one.
  if (Candidate.GatheredLoadsEntriesFirst.has_value() &&
      EntryState == TreeEntry::NeedToGather && S &&
      S.getOpcode() == Instruction::Load && UserTreeIdx.EdgeIdx == UINT_MAX &&
      !UserTreeIdx.UserTE)
    return nullptr;
  Candidate.VectorizableTree.push_back(
      std::make_unique<TreeEntry>(Candidate.VectorizableTree));
  TreeEntry *Last = Candidate.VectorizableTree.back().get();
  Last->Idx = Candidate.VectorizableTree.size() - 1;
  Last->State = EntryState;
  if (UserTreeIdx.UserTE && UserTreeIdx.EdgeIdx != UINT_MAX)
    Shared.OperandsToTreeEntry.try_emplace(
        std::make_pair(UserTreeIdx.UserTE, UserTreeIdx.EdgeIdx), Last);
  Last->ReuseShuffleIndices.append(ReuseShuffleIndices.begin(),
                                   ReuseShuffleIndices.end());
  if (ReorderIndices.empty()) {
    Last->Scalars.assign(VL.begin(), VL.end());
    if (S)
      Last->setOperations(S);
  } else {
    // Reorder scalars and build final mask.
    Last->Scalars.assign(VL.size(), nullptr);
    transform(ReorderIndices, Last->Scalars.begin(),
              [VL](unsigned Idx) -> Value * {
                if (Idx >= VL.size())
                  return PoisonValue::get(VL.front()->getType());
                return VL[Idx];
              });
    // The main op of the copyable loads stays in the block of the wide load.
    if (S && S.getOpcode() == Instruction::Load &&
        S.areInstructionsWithCopyableElements())
      Last->setOperations(S);
    else if (InstructionsState S = getSameOpcode(Last->Scalars, *TLI))
      Last->setOperations(S);
    Last->ReorderIndices.append(ReorderIndices.begin(), ReorderIndices.end());
  }
  if (EntryState == TreeEntry::SplitVectorize) {
    assert(S && "Split nodes must have operations.");
    Last->setOperations(S);
    SmallPtrSet<Value *, 4> Processed;
    for (Instruction *I : make_isa_range<Instruction>(VL)) {
      auto It = Shared.ScalarsInSplitNodes.find(I);
      if (It == Shared.ScalarsInSplitNodes.end()) {
        Shared.ScalarsInSplitNodes.try_emplace(I).first->getSecond().push_back(
            Last);
        (void)Processed.insert(I);
      } else if (Processed.insert(I).second) {
        assert(!is_contained(It->getSecond(), Last) &&
               "Value already associated with the node.");
        It->getSecond().push_back(Last);
      }
    }
  } else if (!Last->isGather()) {
    if (isa<PHINode>(S.getMainOp()) ||
        isVectorLikeInstWithConstOps(S.getMainOp()) ||
        (!S.areInstructionsWithCopyableElements() &&
         doesNotNeedToSchedule(VL)) ||
        all_of(VL, [&](Value *V) { return S.isNonSchedulable(V); }))
      Last->setDoesNotNeedToSchedule();
    SmallPtrSet<Value *, 4> Processed;
    for (Value *V :
         make_filter_range(VL, [](Value *V) { return !isa<PoisonValue>(V); })) {
      if (S.isCopyableElement(V)) {
        Last->addCopyableElement(V);
        if (isa<LoadInst>(V) && S.getOpcode() == Instruction::Load &&
            Processed.insert(V).second)
          Shared.CopyableLoadsToTreeEntries[V].push_back(Last);
        continue;
      }
      auto It = Shared.ScalarToTreeEntries.find(V);
      if (It == Shared.ScalarToTreeEntries.end()) {
        Shared.ScalarToTreeEntries.try_emplace(V).first->getSecond().push_back(
            Last);
        (void)Processed.insert(V);
      } else if (Processed.insert(V).second) {
        assert(!is_contained(It->getSecond(), Last) &&
               "Value already associated with the node.");
        It->getSecond().push_back(Last);
      }
    }
    // Update the scheduler bundle to point to this TreeEntry.
    assert((!Bundle.getBundle().empty() || Last->doesNotNeedToSchedule()) &&
           "Bundle and VL out of sync");
    if (!Bundle.getBundle().empty()) {
#if !defined(NDEBUG) || defined(EXPENSIVE_CHECKS)
      auto *BundleMember = Bundle.getBundle().begin();
      SmallPtrSet<Value *, 4> Processed;
      for (Value *V : VL) {
        if (S.isNonSchedulable(V) || !Processed.insert(V).second)
          continue;
        ++BundleMember;
      }
      assert(BundleMember == Bundle.getBundle().end() &&
             "Bundle and VL out of sync");
#endif
      Bundle.setTreeEntry(Last);
    }
  } else {
    // Build a map for gathered scalars to the nodes where they are used.
    bool AllConstsOrCasts = true;
    for (Value *V : VL) {
      if (S && S.areInstructionsWithCopyableElements() &&
          S.isCopyableElement(V))
        Last->addCopyableElement(V);
      if (!isConstant(V)) {
        auto *I = dyn_cast<CastInst>(V);
        AllConstsOrCasts &= I && I->getType()->isIntegerTy();
        if (UserTreeIdx.EdgeIdx != UINT_MAX || !UserTreeIdx.UserTE ||
            !UserTreeIdx.UserTE->isGather())
          Shared.ValueToGatherNodes.try_emplace(V).first->getSecond().insert(
              Last);
      }
    }
    if (AllConstsOrCasts)
      Candidate.CastMaxMinBWSizes =
          std::make_pair(std::numeric_limits<unsigned>::max(), 1);
    Shared.MustGather.insert_range(VL);
  }

  if (UserTreeIdx.UserTE)
    Last->UserTreeIndex = UserTreeIdx;
  return Last;
}

bool BoUpSLP::BlockScheduling::areAllOperandsReplacedByCopyableData(
    Instruction *User, Instruction *Op, BoUpSLP &SLP, unsigned NumOps) const {
  assert(NumOps > 0 && "No operands");
  if (ScheduleCopyableDataMap.empty())
    return false;
  SmallDenseMap<TreeEntry *, unsigned> PotentiallyReorderedEntriesCount;
  ArrayRef<TreeEntry *> Entries = SLP.getTreeEntries(User);
  if (Entries.empty())
    return false;
  unsigned CurNumOps = 0;
  for (const Use &U : make_filter_range(
           User->operands(), [&](const Use &U) { return U.get() == Op; })) {
    ++CurNumOps;
    // Check all tree entries, if they have operands replaced by copyable
    // data.
    for (TreeEntry *TE : Entries) {
      unsigned Inc = 0;
      bool IsNonSchedulableWithParentPhiNode =
          TE->doesNotNeedToSchedule() && TE->UserTreeIndex &&
          TE->UserTreeIndex.UserTE->hasState() &&
          TE->UserTreeIndex.UserTE->State != TreeEntry::SplitVectorize &&
          TE->UserTreeIndex.UserTE->getOpcode() == Instruction::PHI;
      // Count the number of unique phi nodes, which are the parent for
      // parent entry, and exit, if all the unique phis are processed.
      if (IsNonSchedulableWithParentPhiNode) {
        SmallPtrSet<Value *, 4> ParentsUniqueUsers;
        const TreeEntry *ParentTE = TE->UserTreeIndex.UserTE;
        for (PHINode *PHI : make_isa_range<PHINode>(ParentTE->Scalars))
          if (ParentsUniqueUsers.insert(PHI).second &&
              is_contained(PHI->incoming_values(), User))
            ++Inc;
      } else {
        Inc = count(TE->Scalars, User);
      }

      // Check if the user is commutative.
      // The commutatives are handled later, as their operands can be
      // reordered.
      // Same applies even for non-commutative cmps, because we can invert
      // their predicate potentially and, thus, reorder the operands.
      bool IsCommutativeUser =
          isCommutative(User) &&
          isCommutableOperand(User, User, U.getOperandNo());
      if (!IsCommutativeUser) {
        Instruction *MainOp = TE->getMatchingMainOpOrAltOp(User);
        IsCommutativeUser = isCommutative(MainOp, User) &&
                            isCommutableOperand(MainOp, User, U.getOperandNo());
      }
      // The commutative user with the same operands can be safely
      // considered as non-commutative, operands reordering does not change
      // the semantics. Same for cmps with the same operands: inverting
      // the predicate does not change the operand columns in this case.
      assert((!IsCommutativeUser ||
              (((isCommutative(User) && isCommutableOperand(User, User, 0) &&
                 isCommutableOperand(User, User, 1)) ||
                (isCommutative(TE->getMatchingMainOpOrAltOp(User), User) &&
                 isCommutableOperand(TE->getMatchingMainOpOrAltOp(User), User,
                                     0) &&
                 isCommutableOperand(TE->getMatchingMainOpOrAltOp(User), User,
                                     1))))) &&
             "Expected commutative user with 2 first commutable operands");
      bool IsCommutativeWithSameOps =
          IsCommutativeUser && User->getOperand(0) == User->getOperand(1);
      if ((!IsCommutativeUser || IsCommutativeWithSameOps) &&
          (!isa<CmpInst>(User) || User->getOperand(0) == User->getOperand(1))) {
        if (CurNumOps != NumOps)
          continue;
        // A reassociated node flattens the operand chain, so the operand
        // may be placed in any operand column rather than at the
        // instruction's operand number.
        if (TE->hasReassocScalars()) {
          bool ReplacedByCopyable = false;
          for (auto It = find(TE->Scalars, User); It != TE->Scalars.end();
               It = find(make_range(std::next(It), TE->Scalars.end()), User)) {
            int Lane = std::distance(TE->Scalars.begin(), It);
            for (unsigned OpIdx : seq<unsigned>(TE->getNumOperands()))
              ReplacedByCopyable |=
                  TE->getOperand(OpIdx)[Lane] == Op &&
                  getScheduleCopyableData(EdgeInfo(TE, OpIdx), Op);
          }
          if (ReplacedByCopyable)
            continue;
          return false;
        }
        EdgeInfo EI(TE, U.getOperandNo());
        if (getScheduleCopyableData(EI, Op))
          continue;
        return false;
      }
      // Only count the occurrence matching this call's NumOps.
      if (CurNumOps != NumOps)
        continue;
      PotentiallyReorderedEntriesCount.try_emplace(TE, 0).first->getSecond() +=
          Inc;
    }
  }
  if (PotentiallyReorderedEntriesCount.empty())
    return true;
  // Check the commutative/cmp entries.
  for (auto &P : PotentiallyReorderedEntriesCount) {
    SmallPtrSet<Value *, 4> ParentsUniqueUsers;
    bool IsNonSchedulableWithParentPhiNode =
        P.first->doesNotNeedToSchedule() && P.first->UserTreeIndex &&
        P.first->UserTreeIndex.UserTE->hasState() &&
        P.first->UserTreeIndex.UserTE->State != TreeEntry::SplitVectorize &&
        P.first->UserTreeIndex.UserTE->getOpcode() == Instruction::PHI;
    auto *It = find(P.first->Scalars, User);
    do {
      assert(It != P.first->Scalars.end() && "User is not in the tree entry");
      int Lane = std::distance(P.first->Scalars.begin(), It);
      assert(Lane >= 0 && "Lane is not found");
      if (isa<StoreInst, InsertValueInst>(User) &&
          !P.first->ReorderIndices.empty())
        Lane = P.first->ReorderIndices[Lane];
      assert(Lane < static_cast<int>(P.first->Scalars.size()) &&
             "Couldn't find extract lane");
      // Count the number of unique phi nodes, which are the parent for
      // parent entry, and exit, if all the unique phis are processed.
      if (IsNonSchedulableWithParentPhiNode) {
        const TreeEntry *ParentTE = P.first->UserTreeIndex.UserTE;
        Value *User = ParentTE->Scalars[Lane];
        if (!ParentsUniqueUsers.insert(User).second) {
          It = find(make_range(std::next(It), P.first->Scalars.end()), User);
          continue;
        }
      }
      // Flattened nodes may place an operand in any column; scan all of
      // them so copyable scheduling does not double-count.
      for (unsigned OpIdx :
           seq<unsigned>(P.first->hasReassocScalars()
                             ? P.first->getNumOperands()
                             : getNumberOfPotentiallyCommutativeOps(
                                   P.first->getMainOp()))) {
        if (P.first->getOperand(OpIdx)[Lane] == Op &&
            getScheduleCopyableData(EdgeInfo(P.first, OpIdx), Op))
          --P.getSecond();
      }
      // If parent node is schedulable, it will be handled correctly.
      It = find(make_range(std::next(It), P.first->Scalars.end()), User);
    } while (It != P.first->Scalars.end());
  }
  return all_of(PotentiallyReorderedEntriesCount,
                [&](const auto &P) { return P.second == NumOps - 1; });
}

template <typename ReadyListType>
void BoUpSLP::BlockScheduling::schedule(const BoUpSLP &R,
                                        const InstructionsState &S,
                                        const EdgeInfo &EI,
                                        ScheduleEntity *Data,
                                        ReadyListType &ReadyList) {
  // The lanes of the scalars of the big tree entries are collected once,
  // otherwise the search for the lanes of each bundle member is linear.
  DenseMap<const TreeEntry *,
           SmallDenseMap<const Value *, SmallVector<unsigned, 1>>>
      TreeEntryLanes;
  auto GetLanes = [&](const TreeEntry *TE, const Value *V) {
    constexpr unsigned SmallTreeEntrySize = 16;
    SmallVector<unsigned, 1> Lanes;
    if (TE->Scalars.size() <= SmallTreeEntrySize) {
      for (auto [Lane, Scalar] : enumerate(TE->Scalars))
        if (Scalar == V)
          Lanes.push_back(Lane);
      return Lanes;
    }
    auto [It, Inserted] = TreeEntryLanes.try_emplace(TE);
    if (Inserted)
      for (auto [Lane, Scalar] : enumerate(TE->Scalars))
        It->second[Scalar].push_back(Lane);
    return It->second.lookup(V);
  };
  auto ProcessBundleMember = [&](ScheduleEntity *BundleMember,
                                 ArrayRef<ScheduleBundle *> Bundles) {
    // Handle the def-use chain dependencies.

    // Decrement the unscheduled counter and insert to ready list if ready.
    auto DecrUnsched = [&](auto *Data, bool IsControl = false) {
      if ((IsControl || Data->hasValidDependencies()) &&
          Data->incrementUnscheduledDeps(-1) == 0) {
        // There are no more unscheduled dependencies after
        // decrementing, so we can put the dependent instruction
        // into the ready list.
        SmallVector<ScheduleBundle *, 1> CopyableBundle;
        ArrayRef<ScheduleBundle *> Bundles;
        if (auto *CD = dyn_cast<ScheduleCopyableData>(Data)) {
          CopyableBundle.push_back(&CD->getBundle());
          Bundles = CopyableBundle;
        } else {
          Bundles = getScheduleBundles(Data->getInst());
        }
        if (!Bundles.empty()) {
          for (ScheduleBundle *Bundle : Bundles) {
            if (!Bundle->hasUnscheduledDeps()) {
              assert(!Bundle->isScheduled() &&
                     "already scheduled bundle gets ready");
              ReadyList.insert(Bundle);
              LLVM_DEBUG(dbgs() << "SLP:    gets ready: " << *Bundle << "\n");
            }
          }
          return;
        }
        assert(!Data->isScheduled() && "already scheduled bundle gets ready");
        assert(!isa<ScheduleCopyableData>(Data) &&
               "Expected non-copyable data");
        ReadyList.insert(Data);
        LLVM_DEBUG(dbgs() << "SLP:    gets ready: " << *Data << "\n");
      }
    };

    auto DecrUnschedForInst = [&](Instruction *User, unsigned OpIdx,
                                  Instruction *I) {
      if (!ScheduleCopyableDataMap.empty()) {
        SmallVector<ScheduleCopyableData *> CopyableData =
            getScheduleCopyableData(User, OpIdx, I);
        bool ReleasedAsCopyable = false;
        // Copyable elements modeled on a copyable user lane depend on
        // the user's copyable scheduling data, not on the user itself,
        // and are released when that copyable data is scheduled. The
        // user's own schedule data still carries the def-use dependency
        // in this case, so it must be released below.
        auto IsNotCopyable = [&](ScheduleCopyableData *CD) {
          return !CD->getEdgeInfo().UserTE->isCopyableElement(User);
        };
        for (ScheduleCopyableData *CD :
             make_filter_range(CopyableData, IsNotCopyable)) {
          DecrUnsched(CD, /*IsControl=*/false);
          ReleasedAsCopyable = true;
        }
        if (ReleasedAsCopyable)
          return;
      }
      if (ScheduleData *OpSD = getScheduleData(I))
        DecrUnsched(OpSD, /*IsControl=*/false);
    };

    // If BundleMember is a vector bundle, its operands may have been
    // reordered during buildTree(). We therefore need to get its operands
    // through the TreeEntry.
    if (!Bundles.empty()) {
      auto *In = BundleMember->getInst();
      // Count uses of each instruction operand.
      SmallDenseMap<const Instruction *, unsigned> OperandsUses;
      unsigned TotalOpCount = 0;
      if (isa<ScheduleCopyableData>(BundleMember)) {
        // Copyable data is used only once (uses itself).
        TotalOpCount = OperandsUses[In] = 1;
      } else {
        for (const Use &U : In->operands()) {
          if (auto *I = dyn_cast<Instruction>(U.get())) {
            auto Res = OperandsUses.try_emplace(I, 0);
            unsigned ExtraDeps = 1;
            // Count all expanded operands in the binops.
            for (ScheduleBundle *Bundle : Bundles) {
              if (const TreeEntry *TE = Bundle->getTreeEntry()) {
                if (TE->isExpandedBinOp(In))
                  ++ExtraDeps;
              } else if (S.isExpandedBinOp(In)) {
                ++ExtraDeps;
              }
            }
            Res.first->getSecond() += ExtraDeps;
            TotalOpCount += ExtraDeps;
          }
        }
      }
      // Tracks whether the bundle member instruction itself shows up in
      // some operand column of its node (only copyable elements modeled
      // through their own operands, like absorbed fmuls, do not).
      bool FoundInOpColumns = false;
      // Decrement the unscheduled counter and insert to ready list if
      // ready.
      auto DecrUnschedForInst =
          [&](Instruction *I, TreeEntry *UserTE, unsigned OpIdx,
              SmallDenseSet<std::pair<const ScheduleEntity *, unsigned>>
                  &Checked,
              bool IsExpandedOperand = false, bool CopyableDepsOnly = false) {
            if (!ScheduleCopyableDataMap.empty()) {
              const EdgeInfo EI = {UserTE, OpIdx};
              if (ScheduleCopyableData *CD = getScheduleCopyableData(EI, I)) {
                if (!Checked.insert(std::make_pair(CD, OpIdx)).second)
                  return;
                DecrUnsched(CD, /*IsControl=*/false);
                return;
              }
            }
            if (CopyableDepsOnly)
              return;
            auto It = OperandsUses.find(I);
            if (It == OperandsUses.end()) {
              // Column value may be a peeled intermediate, not a direct
              // operand of In; its deps are released when it is scheduled.
              LLVM_DEBUG(dbgs() << "SLP:   operand " << *I
                                << " not modeled as a direct operand of " << *In
                                << ", skipping.\n");
              return;
            }
            if (It->second > 0) {
              if (ScheduleData *OpSD = getScheduleData(I)) {
                if (!IsExpandedOperand &&
                    !Checked.insert(std::make_pair(OpSD, OpIdx)).second)
                  return;
                --It->getSecond();
                assert(TotalOpCount > 0 && "No more operands to decrement");
                --TotalOpCount;
                DecrUnsched(OpSD, /*IsControl=*/false);
              } else {
                --It->getSecond();
                assert(TotalOpCount > 0 && "No more operands to decrement");
                --TotalOpCount;
              }
            }
          };

      SmallDenseSet<std::pair<const ScheduleEntity *, unsigned>> Checked;
      for (ScheduleBundle *Bundle : Bundles) {
        if (ScheduleCopyableDataMap.empty() && TotalOpCount == 0)
          break;
        SmallPtrSet<Value *, 4> ParentsUniqueUsers;
        // Need to search for the lane since the tree entry can be
        // reordered.
        SmallVector<unsigned, 1> InLanes = GetLanes(Bundle->getTreeEntry(), In);
        assert(!InLanes.empty() && "Couldn't find extract lane");
        bool IsNonSchedulableWithParentPhiNode =
            Bundle->getTreeEntry()->doesNotNeedToSchedule() &&
            Bundle->getTreeEntry()->UserTreeIndex &&
            Bundle->getTreeEntry()->UserTreeIndex.UserTE->hasState() &&
            Bundle->getTreeEntry()->UserTreeIndex.UserTE->State !=
                TreeEntry::SplitVectorize &&
            Bundle->getTreeEntry()->UserTreeIndex.UserTE->getOpcode() ==
                Instruction::PHI;
        for (int Lane : InLanes) {
          if (isa<StoreInst, InsertValueInst>(In) &&
              !Bundle->getTreeEntry()->ReorderIndices.empty())
            Lane = Bundle->getTreeEntry()->ReorderIndices[Lane];
          assert(Lane <
                     static_cast<int>(Bundle->getTreeEntry()->Scalars.size()) &&
                 "Couldn't find extract lane");

          // Since vectorization tree is being built recursively this
          // assertion ensures that the tree entry has all operands set
          // before reaching this code. Couple of exceptions known at the
          // moment are extracts where their second (immediate) operand is
          // not added. Since immediates do not affect scheduler behavior
          // this is considered okay.
          assert(In &&
                 (isa<ExtractValueInst, ExtractElementInst, CallBase>(In) ||
                  In->getNumOperands() ==
                      Bundle->getTreeEntry()->getNumOperands() ||
                  (isa<ZExtInst>(In) && Bundle->getTreeEntry()->getOpcode() ==
                                            Instruction::Select) ||
                  Bundle->getTreeEntry()->isCopyableElement(In) ||
                  Bundle->getTreeEntry()->hasReassocScalars()) &&
                 "Missed TreeEntry operands?");

          // Count the number of unique phi nodes, which are the parent
          // entry, and handle the non-copyable deps only on the first lane
          // for each such phi. Copyable deps are counted per operand column
          // lane and are released on every lane.
          bool CopyableDepsOnly =
              IsNonSchedulableWithParentPhiNode &&
              !ParentsUniqueUsers
                   .insert(Bundle->getTreeEntry()
                               ->UserTreeIndex.UserTE->Scalars[Lane])
                   .second;

          // A blended-load operand node is the synthetic blend mask, not an
          // IR operand of the load. Use the real pointer operand for
          // scheduling so the def-use counters stay balanced; the mask is
          // available earlier through the pointer's select.
          bool IsBlended =
              Bundle->getTreeEntry()->State == TreeEntry::BlendedLoadVectorize;
          for (unsigned OpIdx :
               seq<unsigned>(Bundle->getTreeEntry()->getNumOperands()))
            if (auto *I = dyn_cast<Instruction>(
                    IsBlended
                        ? In->getOperand(OpIdx)
                        : Bundle->getTreeEntry()->getOperand(OpIdx)[Lane])) {
              FoundInOpColumns |= (I == In) && !CopyableDepsOnly;
              LLVM_DEBUG(dbgs()
                         << "SLP:   check for readiness (def): " << *I << "\n");
              DecrUnschedForInst(
                  I, Bundle->getTreeEntry(), OpIdx, Checked,
                  Bundle->getTreeEntry()->isExpandedOperand(In, OpIdx),
                  /*CopyableDepsOnly=*/CopyableDepsOnly);
            }
        }
      }
      // A copyable element absorbed into its user modeling (e.g. a
      // copyable fmul turned into fmuladd(a, b, -0.0)) does not appear in
      // the operand columns of its own node, so the scan above never
      // releases the schedule data of the copyable instruction itself.
      // Release it here to keep the unscheduled-deps counters balanced,
      // consuming its self-use count so the reassociated-operand release
      // below cannot release the same schedule data twice.
      if (isa<ScheduleCopyableData>(BundleMember) && !FoundInOpColumns) {
        auto UseIt = OperandsUses.find(In);
        if (UseIt != OperandsUses.end() && UseIt->second > 0) {
          --UseIt->getSecond();
          --TotalOpCount;
        }
        if (ScheduleData *OpSD = getScheduleData(In))
          DecrUnsched(OpSD, /*IsControl=*/false);
      }
      // Vector intrinsics may keep some arguments scalar (e.g. the
      // exponent of llvm.powi). Such scalar arguments are not modeled as
      // tree-entry operands, so the per-lane loop above never releases the
      // dependency that calculateDependencies() registered for the
      // definition feeding such an argument. Release it here to keep the
      // unscheduled-deps counters balanced; otherwise the operand's bundle
      // may never become ready and scheduling would assert.
      if (TotalOpCount > 0) {
        if (auto *CI = dyn_cast<CallInst>(In)) {
          Intrinsic::ID ID = getVectorIntrinsicIDForCall(CI, R.TLI);
          for (unsigned ArgIdx : seq<unsigned>(CI->arg_size())) {
            if (!isVectorIntrinsicWithScalarOpAtArg(ID, ArgIdx, R.TTI))
              continue;
            auto *OpI = dyn_cast<Instruction>(CI->getArgOperand(ArgIdx));
            if (!OpI)
              continue;
            auto UseIt = OperandsUses.find(OpI);
            if (UseIt == OperandsUses.end() || UseIt->second == 0)
              continue;
            --UseIt->getSecond();
            --TotalOpCount;
            if (ScheduleData *OpSD = getScheduleData(OpI)) {
              LLVM_DEBUG(dbgs() << "SLP:   check for readiness (scalar arg): "
                                << *OpI << "\n");
              DecrUnsched(OpSD, /*IsControl=*/false);
            }
          }
        }
        // Peeled intermediates stay as direct operands but drop out of
        // operand columns; release their scheduling deps here.
        for (const ScheduleBundle *Bundle : Bundles) {
          if (TotalOpCount == 0)
            break;
          TreeEntry *TE = Bundle->getTreeEntry();
          if (!TE->hasReassocScalars())
            continue;
          for (Instruction *OpI :
               make_isa_range<Instruction>(TE->getReassocScalars())) {
            auto UseIt = OperandsUses.find(OpI);
            if (UseIt == OperandsUses.end() || UseIt->second == 0)
              continue;
            LLVM_DEBUG(dbgs() << "SLP:   check for readiness "
                                 "(reassociated operand): "
                              << *OpI << "\n");
            // Copyable deps may live on per-edge ScheduleCopyableData.
            bool ReleasedAsCopyable = false;
            if (!ScheduleCopyableDataMap.empty()) {
              auto MatchesOp = [&](const Use &U) { return U.get() == OpI; };
              for (const Use &U :
                   make_filter_range(In->operands(), MatchesOp)) {
                for (ScheduleCopyableData *CD :
                     getScheduleCopyableData(In, U.getOperandNo(), OpI)) {
                  // Deps of reassoc scalars modeled as copyable tree
                  // operands are released by the operand scan above;
                  // release each remaining dep only once.
                  if (Checked.insert(std::make_pair(CD, U.getOperandNo()))
                          .second)
                    DecrUnsched(CD, /*IsControl=*/false);
                }
              }
              // The dep is released through copyable data only if this
              // very entry models the scalar as a copyable operand on one
              // of its edges, mirroring the dependency calculation;
              // copyable data on some other entry's edge does not cover
              // the dep registered for this entry.
              for (auto It = find(TE->Scalars, In);
                   It != TE->Scalars.end() && !ReleasedAsCopyable;
                   It =
                       find(make_range(std::next(It), TE->Scalars.end()), In)) {
                int Lane = std::distance(TE->Scalars.begin(), It);
                for (unsigned OpIdx : seq<unsigned>(TE->getNumOperands()))
                  ReleasedAsCopyable |=
                      TE->getOperand(OpIdx)[Lane] == OpI &&
                      getScheduleCopyableData(EdgeInfo(TE, OpIdx), OpI);
              }
            }
            if (!ReleasedAsCopyable) {
              if (ScheduleData *OpSD = getScheduleData(OpI))
                for (unsigned I = 0, E = UseIt->second; I != E; ++I)
                  DecrUnsched(OpSD, /*IsControl=*/false);
            }
            TotalOpCount -= UseIt->second;
            UseIt->second = 0;
          }
        }
      }
    } else {
      // If BundleMember is a stand-alone instruction, no operand reordering
      // has taken place, so we directly access its operands.
      for (Use &U : BundleMember->getInst()->operands()) {
        if (auto *I = dyn_cast<Instruction>(U.get())) {
          LLVM_DEBUG(dbgs()
                     << "SLP:   check for readiness (def): " << *I << "\n");
          DecrUnschedForInst(BundleMember->getInst(), U.getOperandNo(), I);
        }
      }
    }
    // Handle the memory dependencies.
    auto *SD = dyn_cast<ScheduleData>(BundleMember);
    if (!SD)
      return;
    for (ScheduleData *MemoryDep : SD->getMemoryDependencies()) {
      // There are no more unscheduled dependencies after decrementing,
      // so we can put the dependent instruction into the ready list.
      LLVM_DEBUG(dbgs() << "SLP:   check for readiness (mem): " << *MemoryDep
                        << "\n");
      DecrUnsched(MemoryDep);
    }
    // Handle the control dependencies.
    for (ScheduleData *Dep : SD->getControlDependencies()) {
      // There are no more unscheduled dependencies after decrementing,
      // so we can put the dependent instruction into the ready list.
      LLVM_DEBUG(dbgs() << "SLP:   check for readiness (ctrl): " << *Dep
                        << "\n");
      DecrUnsched(Dep, /*IsControl=*/true);
    }
  };
  if (auto *SD = dyn_cast<ScheduleData>(Data)) {
    SD->setScheduled(/*Scheduled=*/true);
    LLVM_DEBUG(dbgs() << "SLP:   schedule " << *SD << "\n");
    SmallVector<std::unique_ptr<ScheduleBundle>> PseudoBundles;
    SmallVector<ScheduleBundle *> Bundles;
    Instruction *In = SD->getInst();
    ArrayRef<TreeEntry *> Entries = R.getTreeEntries(In);
    if (!Entries.empty()) {
      for (TreeEntry *TE : make_filter_range(Entries, [&](TreeEntry *TE) {
             return isa<ExtractValueInst, ExtractElementInst, CallBase>(In) ||
                    In->getNumOperands() == TE->getNumOperands() ||
                    TE->hasReassocScalars();
           })) {
        auto &BundlePtr =
            PseudoBundles.emplace_back(std::make_unique<ScheduleBundle>());
        BundlePtr->setTreeEntry(TE);
        BundlePtr->add(SD);
        Bundles.push_back(BundlePtr.get());
      }
    }
    ProcessBundleMember(SD, Bundles);
  } else {
    ScheduleBundle &Bundle = *cast<ScheduleBundle>(Data);
    Bundle.setScheduled(/*Scheduled=*/true);
    LLVM_DEBUG(dbgs() << "SLP:   schedule " << Bundle << "\n");
    auto AreAllBundlesScheduled = [&](const ScheduleEntity *SD,
                                      ArrayRef<ScheduleBundle *> SDBundles) {
      if (isa<ScheduleCopyableData>(SD))
        return true;
      return !SDBundles.empty() &&
             all_of(SDBundles, [&](const ScheduleBundle *SDBundle) {
               return SDBundle->isScheduled();
             });
    };
    for (ScheduleEntity *SD : Bundle.getBundle()) {
      ArrayRef<ScheduleBundle *> SDBundles;
      if (!isa<ScheduleCopyableData>(SD))
        SDBundles = getScheduleBundles(SD->getInst());
      if (!AreAllBundlesScheduled(SD, SDBundles))
        continue;
      SD->setScheduled(/*Scheduled=*/true);
      Instruction *In = SD->getInst();
      // The instruction may also belong to tree entries that do not need
      // scheduling (e.g. all their values are used outside the block), so
      // no schedule bundle is registered for them. Such an entry can still
      // model one of this instruction's operands as a copyable element, or
      // model the instruction itself as an expanded binop, registered on
      // that non-scheduled parent edge. That dependency would never be
      // decremented when the instruction is scheduled through a different
      // bundle, leaving the operand's bundle permanently unscheduled and
      // tripping the unscheduled-deps assertion. Add pseudo-bundles for
      // these missing tree entries, so their operand dependencies are
      // decremented here as well. Real operand dependencies are protected
      // against double counting by the per-operand use counter.
      if (isa<ScheduleCopyableData>(SD) ||
          (ScheduleCopyableDataMap.empty() &&
           none_of(R.getTreeEntries(In), [&](const TreeEntry *TE) {
             return TE->isExpandedBinOp(In);
           }))) {
        ProcessBundleMember(SD, isa<ScheduleCopyableData>(SD) ? &Bundle
                                                              : SDBundles);
        continue;
      }
      SmallVector<std::unique_ptr<ScheduleBundle>> PseudoBundles;
      SmallVector<ScheduleBundle *> AllBundles(SDBundles.begin(),
                                               SDBundles.end());
      for (TreeEntry *TE :
           make_filter_range(R.getTreeEntries(In), [&](TreeEntry *TE) {
             return !TE->isCopyableElement(In);
           })) {
        if (!isa<ExtractValueInst, ExtractElementInst, CallBase>(In) &&
            In->getNumOperands() != TE->getNumOperands() &&
            !TE->hasReassocScalars())
          continue;
        if (any_of(SDBundles, [&](const ScheduleBundle *SDBundle) {
              return SDBundle->getTreeEntry() == TE;
            }))
          continue;
        ScheduleBundle &PseudoBundle =
            *PseudoBundles.emplace_back(std::make_unique<ScheduleBundle>());
        PseudoBundle.setTreeEntry(TE);
        PseudoBundle.add(SD);
        AllBundles.push_back(&PseudoBundle);
      }
      ProcessBundleMember(SD, AllBundles);
    }
  }
}

template void BoUpSLP::BlockScheduling::schedule(const BoUpSLP &,
                                                 const InstructionsState &,
                                                 const EdgeInfo &,
                                                 ScheduleEntity *,
                                                 SetVector<ScheduleEntity *> &);
template void BoUpSLP::BlockScheduling::schedule(
    const BoUpSLP &, const InstructionsState &, const EdgeInfo &,
    ScheduleEntity *, std::set<ScheduleEntity *, ScheduleDataCompare> &);
