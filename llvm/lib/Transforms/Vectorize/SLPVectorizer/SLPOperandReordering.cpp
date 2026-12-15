//===- SLPOperandReordering.cpp - SLP operand ordering --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SLPOperandReordering.h"
#include "SLPCompatibilityAnalysis.h"
#include "SLPMemoryUtils.h"
#include "SLPTypeUtils.h"
#include "SLPUtils.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/User.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/TypeSize.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <utility>

using namespace llvm;
using namespace llvm::PatternMatch;
using namespace llvm::slpvectorizer;

int LookAheadHeuristics::getShallowScore(Value *V1, Value *V2, Instruction *U1,
                                         Instruction *U2,
                                         ArrayRef<Value *> MainAltOps) const {
  if (!isValidElementType(V1->getType(), Ctx.ReVec) ||
      !isValidElementType(V2->getType(), Ctx.ReVec))
    return LookAheadHeuristics::ScoreFail;

  if (V1 == V2) {
    if (isa<LoadInst>(V1)) {
      // Returns true if the users of V1 and V2 won't need to be extracted.
      auto AllUsersAreInternal = [U1, U2, this](Value *V1, Value *V2) {
        // Bail out if we have too many uses to save compilation time.
        if (V1->hasNUsesOrMore(UsesLimit) || V2->hasNUsesOrMore(UsesLimit))
          return false;

        auto AllUsersVectorized = [U1, U2, this](Value *V) {
          return llvm::all_of(V->users(), [U1, U2, this](Value *U) {
            return U == U1 || U == U2 || Ctx.IsVectorized(U);
          });
        };
        return AllUsersVectorized(V1) && AllUsersVectorized(V2);
      };
      // A broadcast of a load can be cheaper on some targets.
      if (Ctx.TTI.isLegalBroadcastLoad(V1->getType(),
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
    if (Ctx.ShareTreeEntry(V1, V2))
      return LookAheadHeuristics::ScoreSplatLoads;
    return LookAheadHeuristics::ScoreFail;
  };

  auto *LI1 = dyn_cast<LoadInst>(V1);
  auto *LI2 = dyn_cast<LoadInst>(V2);
  if (LI1 && LI2) {
    if (LI1->getParent() != LI2->getParent() || !LI1->isSimple() ||
        !LI2->isSimple())
      return CheckSameEntryOrFail();

    std::optional<int64_t> Dist = Ctx.Cache.getPointersDiff(
        LI1->getType(), LI1->getPointerOperand(), LI2->getType(),
        LI2->getPointerOperand(), Ctx.DL, Ctx.SE, /*StrictCheck=*/true);
    if (!Dist || *Dist == 0) {
      if (getUnderlyingObject(LI1->getPointerOperand()) ==
              getUnderlyingObject(LI2->getPointerOperand()) &&
          Ctx.TTI.isLegalMaskedGather(getWidenedType(LI1->getType(), NumLanes),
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
    InstructionsState S = getSameOpcode(Ops, Ctx.TLI);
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

int LookAheadHeuristics::getScoreAtLevelRec(
    Value *LHS, Value *RHS, Instruction *U1, Instruction *U2, int CurrLevel,
    ArrayRef<Value *> MainAltOps) const {

  // Get the shallow score of V1 and V2.
  int ShallowScoreAtThisLevel = getShallowScore(LHS, RHS, U1, U2, MainAltOps);

  // If reached MaxLevel,
  //  or if V1 and V2 are not instructions,
  //  or if they are SPLAT,
  //  or if they are not consecutive,
  //  or if profitable to vectorize loads or extractelements, early return
  //  the current cost.
  auto *I1 = dyn_cast<Instruction>(LHS);
  auto *I2 = dyn_cast<Instruction>(RHS);
  if (CurrLevel == MaxLevel || !(I1 && I2) || I1 == I2 ||
      ShallowScoreAtThisLevel == LookAheadHeuristics::ScoreFail ||
      (((isa<LoadInst>(I1) && isa<LoadInst>(I2)) ||
        (I1->getNumOperands() > 2 && I2->getNumOperands() > 2) ||
        (isa<ExtractElementInst>(I1) && isa<ExtractElementInst>(I2))) &&
       ShallowScoreAtThisLevel))
    return ShallowScoreAtThisLevel;
  assert(I1 && I2 && "Should have early exited.");

  // Contains the I2 operand indexes that got matched with I1 operands.
  SmallSet<unsigned, 4> Op2Used;

  // Recursion towards the operands of I1 and I2. We are trying all possible
  // operand pairs, and keeping track of the best score.
  if (I1->getNumOperands() != I2->getNumOperands())
    return LookAheadHeuristics::ScoreSameOpcode;
  for (unsigned OpIdx1 = 0, NumOperands1 = I1->getNumOperands();
       OpIdx1 != NumOperands1; ++OpIdx1) {
    // Try to pair op1I with the best operand of I2.
    int MaxTmpScore = 0;
    unsigned MaxOpIdx2 = 0;
    bool FoundBest = false;
    // If I2 is commutative try all combinations.
    unsigned FromIdx = isCommutative(I2) ? 0 : OpIdx1;
    unsigned ToIdx = isCommutative(I2)
                         ? I2->getNumOperands()
                         : std::min(I2->getNumOperands(), OpIdx1 + 1);
    assert(FromIdx <= ToIdx && "Bad index");
    for (unsigned OpIdx2 = FromIdx; OpIdx2 != ToIdx; ++OpIdx2) {
      // Skip operands already paired with OpIdx1.
      if (Op2Used.count(OpIdx2))
        continue;
      // Recursively calculate the cost at each level
      int TmpScore =
          getScoreAtLevelRec(I1->getOperand(OpIdx1), I2->getOperand(OpIdx2), I1,
                             I2, CurrLevel + 1, {});
      // Look for the best score.
      if (TmpScore > LookAheadHeuristics::ScoreFail && TmpScore > MaxTmpScore) {
        MaxTmpScore = TmpScore;
        MaxOpIdx2 = OpIdx2;
        FoundBest = true;
      }
    }
    if (FoundBest) {
      // Pair {OpIdx1, MaxOpIdx2} was found to be best. Never revisit it.
      Op2Used.insert(MaxOpIdx2);
      ShallowScoreAtThisLevel += MaxTmpScore;
    }
  }
  return ShallowScoreAtThisLevel;
}

namespace {
/// A helper data structure to hold the operands of a vector of instructions.
/// This supports a fixed vector length for all operand vectors.
class VLOperands {
  using ValueList = SLPOperandList;

  /// For each operand we need (i) the value, and (ii) the opcode that it
  /// would be attached to if the expression was in a left-linearized form.
  /// This is required to avoid illegal operand reordering.
  /// For example:
  /// \verbatim
  ///                         0 Op1
  ///                         |/
  /// Op1 Op2   Linearized    + Op2
  ///   \ /     ---------->   |/
  ///    -                    -
  ///
  /// Op1 - Op2            (0 + Op1) - Op2
  /// \endverbatim
  ///
  /// Value Op1 is attached to a '+' operation, and Op2 to a '-'.
  ///
  /// Another way to think of this is to track all the operations across the
  /// path from the operand all the way to the root of the tree and to
  /// calculate the operation that corresponds to this path. For example, the
  /// path from Op2 to the root crosses the RHS of the '-', therefore the
  /// corresponding operation is a '-' (which matches the one in the
  /// linearized tree, as shown above).
  ///
  /// For lack of a better term, we refer to this operation as Accumulated
  /// Path Operation (APO).
  struct OperandData {
    OperandData() = default;
    OperandData(Value *V, bool APO, bool IsUsed, size_t RootUsersKey = 0)
        : V(V), APO(APO), IsUsed(IsUsed), RootUsersKey(RootUsersKey) {}
    /// The operand value.
    Value *V = nullptr;
    /// TreeEntries only allow a single opcode, or an alternate sequence of
    /// them (e.g, +, -). Therefore, we can safely use a boolean value for the
    /// APO. It is set to 'true' if 'V' is attached to an inverse operation
    /// in the left-linearized form (e.g., Sub/Div), and 'false' otherwise
    /// (e.g., Add/Mul)
    bool APO = false;
    /// Helper data for the reordering function.
    bool IsUsed = false;
    /// Key of the binary users of the lane root, which also use this
    /// operand, like the subtraction in s = a + b; e = s - b. 0 if none.
    size_t RootUsersKey = 0;
  };

  /// \returns the key of the binary users of \p Root, which also use its
  /// operand \p Op, built from the keys of the users and the operand
  /// positions of \p Root in the non-commutative users.
  size_t getRootUsersKey(Instruction *Root, Value *Op) const {
    if (Root->hasNUsesOrMore(UsesLimit))
      return 0;
    // The users come in no particular order, so their keys are summed.
    size_t Key = 0;
    for (User *U : Root->users()) {
      auto *BO = dyn_cast<BinaryOperator>(U);
      if (BO && is_contained(BO->operands(), Op))
        Key += hash_combine(generateKeySubkey(BO, &TLI,
                                              /*LoadsSubkeyGenerator=*/nullptr,
                                              /*AllowAlternate=*/false)
                                .first,
                            !BO->isCommutative() && BO->getOperand(0) == Root);
    }
    return Key;
  }

  /// During operand reordering, we are trying to select the operand at lane
  /// that matches best with the operand at the neighboring lane. Our
  /// selection is based on the type of value we are looking for. For example,
  /// if the neighboring lane has a load, we need to look for a load that is
  /// accessing a consecutive address. These strategies are summarized in the
  /// 'ReorderingMode' enumerator.
  enum class ReorderingMode {
    Load,     ///< Matching loads to consecutive memory addresses
    Opcode,   ///< Matching instructions based on opcode (same or alternate)
    Constant, ///< Matching constants
    Splat,    ///< Matching the same instruction multiple times (broadcast)
    Failed,   ///< We failed to create a vectorizable group
  };

  using OperandDataVec = SmallVector<OperandData, 2>;

  /// A vector of operand vectors.
  SmallVector<OperandDataVec, 4> OpsVec;
  /// When VL[0] is IntrinsicInst, ArgSize is CallBase::arg_size. When VL[0]
  /// is not IntrinsicInst, ArgSize is User::getNumOperands.
  unsigned ArgSize = 0;

  const TargetLibraryInfo &TLI;
  const LookAheadHeuristics::Context &LookAheadCtx;
  function_ref<bool(Instruction *)> AreAllUsersVectorized;
  int LookAheadDepth;
  const Loop *L = nullptr;

  /// \returns the operand data at \p OpIdx and \p Lane.
  OperandData &getData(unsigned OpIdx, unsigned Lane) {
    return OpsVec[OpIdx][Lane];
  }

  /// \returns the operand data at \p OpIdx and \p Lane. Const version.
  const OperandData &getData(unsigned OpIdx, unsigned Lane) const {
    return OpsVec[OpIdx][Lane];
  }

  /// Clears the used flag for all entries.
  void clearUsed() {
    for (unsigned OpIdx = 0, NumOperands = getNumOperands();
         OpIdx != NumOperands; ++OpIdx)
      for (unsigned Lane = 0, NumLanes = getNumLanes(); Lane != NumLanes;
           ++Lane)
        OpsVec[OpIdx][Lane].IsUsed = false;
  }

  /// Swap the operand at \p OpIdx1 with that one at \p OpIdx2.
  void swap(unsigned OpIdx1, unsigned OpIdx2, unsigned Lane) {
    std::swap(OpsVec[OpIdx1][Lane], OpsVec[OpIdx2][Lane]);
  }

  /// \param Lane lane of the operands under analysis.
  /// \param OpIdx operand index in \p Lane lane we're looking the best
  /// candidate for.
  /// \param Idx operand index of the current candidate value.
  /// \returns The additional score due to possible broadcasting of the
  /// elements in the lane. It is more profitable to have power-of-2 unique
  /// elements in the lane, it will be vectorized with higher probability
  /// after removing duplicates. Currently the SLP vectorizer supports only
  /// vectorization of the power-of-2 number of unique scalars.
  int getSplatScore(unsigned Lane, unsigned OpIdx, unsigned Idx,
                    const SmallBitVector &UsedLanes) const {
    Value *IdxLaneV = getData(Idx, Lane).V;
    if (!isa<Instruction>(IdxLaneV) || IdxLaneV == getData(OpIdx, Lane).V ||
        isa<ExtractElementInst>(IdxLaneV))
      return 0;
    SmallDenseMap<Value *, unsigned, 4> Uniques;
    for (unsigned Ln : seq<unsigned>(getNumLanes())) {
      if (Ln == Lane)
        continue;
      Value *OpIdxLnV = getData(OpIdx, Ln).V;
      if (!isa<Instruction>(OpIdxLnV))
        return 0;
      Uniques.try_emplace(OpIdxLnV, Ln);
    }
    unsigned UniquesCount = Uniques.size();
    auto IdxIt = Uniques.find(IdxLaneV);
    unsigned UniquesCntWithIdxLaneV =
        IdxIt != Uniques.end() ? UniquesCount : UniquesCount + 1;
    Value *OpIdxLaneV = getData(OpIdx, Lane).V;
    auto OpIdxIt = Uniques.find(OpIdxLaneV);
    unsigned UniquesCntWithOpIdxLaneV =
        OpIdxIt != Uniques.end() ? UniquesCount : UniquesCount + 1;
    if (UniquesCntWithIdxLaneV == UniquesCntWithOpIdxLaneV)
      return 0;
    return std::min(
               bit_ceil(UniquesCntWithOpIdxLaneV) - UniquesCntWithOpIdxLaneV,
               UniquesCntWithOpIdxLaneV - bit_floor(UniquesCntWithOpIdxLaneV)) -
           ((IdxIt != Uniques.end() && UsedLanes.test(IdxIt->second))
                ? UniquesCntWithIdxLaneV - bit_floor(UniquesCntWithIdxLaneV)
                : bit_ceil(UniquesCntWithIdxLaneV) - UniquesCntWithIdxLaneV);
  }

  /// \param Lane lane of the operands under analysis.
  /// \param OpIdx operand index in \p Lane lane we're looking the best
  /// candidate for.
  /// \param Idx operand index of the current candidate value.
  /// \returns The additional score for the scalar which users are all
  /// vectorized.
  int getExternalUseScore(unsigned Lane, unsigned OpIdx, unsigned Idx) const {
    Value *IdxLaneV = getData(Idx, Lane).V;
    Value *OpIdxLaneV = getData(OpIdx, Lane).V;
    // Do not care about number of uses for vector-like instructions
    // (extractelement/extractvalue with constant indices), they are extracts
    // themselves and already externally used. Vectorization of such
    // instructions does not add extra extractelement instruction, just may
    // remove it.
    if (isVectorLikeInstWithConstOps(IdxLaneV) &&
        isVectorLikeInstWithConstOps(OpIdxLaneV))
      return LookAheadHeuristics::ScoreAllUserVectorized;
    auto *IdxLaneI = dyn_cast<Instruction>(IdxLaneV);
    if (!IdxLaneI || !isa<Instruction>(OpIdxLaneV))
      return 0;
    return AreAllUsersVectorized(IdxLaneI)
               ? LookAheadHeuristics::ScoreAllUserVectorized
               : 0;
  }

  /// Score scaling factor for fully compatible instructions but with
  /// different number of external uses. Allows better selection of the
  /// instructions with less external uses.
  static constexpr int ScoreScaleFactor = 10;
  /// Scale factor for constants only.
  static constexpr int ScoreConstantScaleFactor = 6;

  /// \Returns the look-ahead score, which tells us how much the sub-trees
  /// rooted at \p LHS and \p RHS match, the more they match the higher the
  /// score. This helps break ties in an informed way when we cannot decide on
  /// the order of the operands by just considering the immediate
  /// predecessors.
  int getLookAheadScore(Value *LHS, Value *RHS, ArrayRef<Value *> MainAltOps,
                        int Lane, unsigned OpIdx, unsigned Idx, bool &IsUsed,
                        const SmallBitVector &UsedLanes) {
    LookAheadHeuristics LookAhead(LookAheadCtx, getNumLanes(), LookAheadDepth);
    int Score =
        LookAhead.getScoreAtLevelRec(LHS, RHS, /*U1=*/nullptr, /*U2=*/nullptr,
                                     /*CurrLevel=*/1, MainAltOps);
    if (Score) {
      int SplatScore =
          getSplatScore(Lane, OpIdx, Idx, UsedLanes) * ScoreScaleFactor;
      if (Score <= -SplatScore) {
        // Failed score.
        Score = 0;
      } else {
        Score += SplatScore;
        // Scale score to see the difference between different operands
        // and similar operands but all vectorized/not all vectorized
        // uses. It does not affect actual selection of the best
        // compatible operand in general, just allows to select the
        // operand with all vectorized uses.
        const int SF = (LHS == RHS && isConstant(LHS))
                           ? ScoreConstantScaleFactor
                           : ScoreScaleFactor;
        Score *= SF;
        Score += getExternalUseScore(Lane, OpIdx, Idx);
        IsUsed = true;
      }
    }
    return Score;
  }

  /// Best defined scores per lanes between the passes. Used to choose the
  /// best operand (with the highest score) between the passes.
  /// The key - {Operand Index, Lane}.
  /// The value - the best score between the passes for the lane and the
  /// operand.
  SmallDenseMap<std::pair<unsigned, unsigned>, unsigned, 8> BestScoresPerLanes;

  // Search all operands in Ops[*][Lane] for the one that matches best
  // Ops[OpIdx][LastLane] and return its opreand index.
  // If no good match can be found, return std::nullopt.
  std::optional<unsigned>
  getBestOperand(unsigned OpIdx, int Lane, int LastLane,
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
    BestOp.Score =
        BestScoresPerLanes.try_emplace(std::make_pair(OpIdx, Lane), 0)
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
        if (isa<Constant>(Op) ||
            (!BestOp.Score && L && L->isLoopInvariant(Op))) {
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

  /// Helper for reorderOperandVecs.
  /// \returns the lane that we should start reordering from. This is the one
  /// which has the least number of operands that can freely move about or
  /// less profitable because it already has the most optimal set of operands.
  unsigned getBestLaneToStartReordering() const {
    unsigned Min = UINT_MAX;
    unsigned SameOpNumber = 0;
    // std::pair<unsigned, unsigned> is used to implement a simple voting
    // algorithm and choose the lane with the least number of operands that
    // can freely move about or less profitable because it already has the
    // most optimal set of operands. The first unsigned is a counter for
    // voting, the second unsigned is the counter of lanes with instructions
    // with same/alternate opcodes and same parent basic block.
    MapVector<unsigned, std::pair<unsigned, unsigned>> HashMap;
    // Try to be closer to the original results, if we have multiple lanes
    // with same cost. If 2 lanes have the same cost, use the one with the
    // highest index.
    for (int I = getNumLanes(); I > 0; --I) {
      unsigned Lane = I - 1;
      OperandsOrderData NumFreeOpsHash =
          getMaxNumOperandsThatCanBeReordered(Lane);
      // Compare the number of operands that can move and choose the one with
      // the least number.
      if (NumFreeOpsHash.NumOfAPOs < Min) {
        Min = NumFreeOpsHash.NumOfAPOs;
        SameOpNumber = NumFreeOpsHash.NumOpsWithSameOpcodeParent;
        HashMap.clear();
        HashMap[NumFreeOpsHash.Hash] = std::make_pair(1, Lane);
      } else if (NumFreeOpsHash.NumOfAPOs == Min &&
                 NumFreeOpsHash.NumOpsWithSameOpcodeParent < SameOpNumber) {
        // Select the most optimal lane in terms of number of operands that
        // should be moved around.
        SameOpNumber = NumFreeOpsHash.NumOpsWithSameOpcodeParent;
        HashMap[NumFreeOpsHash.Hash] = std::make_pair(1, Lane);
      } else if (NumFreeOpsHash.NumOfAPOs == Min &&
                 NumFreeOpsHash.NumOpsWithSameOpcodeParent == SameOpNumber) {
        auto [It, Inserted] = HashMap.try_emplace(NumFreeOpsHash.Hash, 1, Lane);
        if (!Inserted)
          ++It->second.first;
      }
    }
    // Select the lane with the minimum counter.
    unsigned BestLane = 0;
    unsigned CntMin = UINT_MAX;
    for (const auto &Data : reverse(HashMap)) {
      if (Data.second.first < CntMin) {
        CntMin = Data.second.first;
        BestLane = Data.second.second;
      }
    }
    return BestLane;
  }

  /// Data structure that helps to reorder operands.
  struct OperandsOrderData {
    /// The best number of operands with the same APOs, which can be
    /// reordered.
    unsigned NumOfAPOs = UINT_MAX;
    /// Number of operands with the same/alternate instruction opcode and
    /// parent.
    unsigned NumOpsWithSameOpcodeParent = 0;
    /// Hash for the actual operands ordering.
    /// Used to count operands, actually their position id and opcode
    /// value. It is used in the voting mechanism to find the lane with the
    /// least number of operands that can freely move about or less profitable
    /// because it already has the most optimal set of operands. Can be
    /// replaced with SmallVector<unsigned> instead but hash code is faster
    /// and requires less memory.
    unsigned Hash = 0;
  };
  /// \returns the maximum number of operands that are allowed to be reordered
  /// for \p Lane and the number of compatible instructions(with the same
  /// parent/opcode). This is used as a heuristic for selecting the first lane
  /// to start operand reordering.
  OperandsOrderData getMaxNumOperandsThatCanBeReordered(unsigned Lane) const {
    unsigned CntTrue = 0;
    unsigned NumOperands = getNumOperands();
    // Operands with the same APO can be reordered. We therefore need to count
    // how many of them we have for each APO, like this: Cnt[APO] = x.
    // Since we only have two APOs, namely true and false, we can avoid using
    // a map. Instead we can simply count the number of operands that
    // correspond to one of them (in this case the 'true' APO), and calculate
    // the other by subtracting it from the total number of operands.
    // Operands with the same instruction opcode and parent are more
    // profitable since we don't need to move them in many cases, with a high
    // probability such lane already can be vectorized effectively.
    bool AllUndefs = true;
    unsigned NumOpsWithSameOpcodeParent = 0;
    Instruction *OpcodeI = nullptr;
    BasicBlock *Parent = nullptr;
    unsigned Hash = 0;
    for (unsigned OpIdx = 0; OpIdx != NumOperands; ++OpIdx) {
      const OperandData &OpData = getData(OpIdx, Lane);
      if (OpData.APO)
        ++CntTrue;
      // Use Boyer-Moore majority voting for finding the majority opcode and
      // the number of times it occurs.
      if (auto *I = dyn_cast<Instruction>(OpData.V)) {
        if (!OpcodeI || !getSameOpcode({OpcodeI, I}, TLI) ||
            I->getParent() != Parent) {
          if (NumOpsWithSameOpcodeParent == 0) {
            NumOpsWithSameOpcodeParent = 1;
            OpcodeI = I;
            Parent = I->getParent();
          } else {
            --NumOpsWithSameOpcodeParent;
          }
        } else {
          ++NumOpsWithSameOpcodeParent;
        }
      }
      Hash = hash_combine(
          Hash, hash_value((OpIdx + 1) * (OpData.V->getValueID() + 1)));
      AllUndefs = AllUndefs && isa<UndefValue>(OpData.V);
    }
    if (AllUndefs)
      return {};
    OperandsOrderData Data;
    Data.NumOfAPOs = std::max(CntTrue, NumOperands - CntTrue);
    Data.NumOpsWithSameOpcodeParent = NumOpsWithSameOpcodeParent;
    Data.Hash = Hash;
    return Data;
  }

  /// Go through the instructions in VL and append their operands.
  void appendOperands(ArrayRef<Value *> VL, ArrayRef<ValueList> Operands,
                      const InstructionsState &S) {
    assert(!Operands.empty() && !VL.empty() && "Bad list of operands");
    assert((empty() || all_of(Operands,
                              [this](const ValueList &VL) {
                                return VL.size() == getNumLanes();
                              })) &&
           "Expected same number of lanes");
    assert(S.valid() && "InstructionsState is invalid.");
    // IntrinsicInst::isCommutative returns true if swapping the first "two"
    // arguments to the intrinsic produces the same result.
    Instruction *MainOp = S.getMainOp();
    ArgSize = getNumberOfPotentiallyCommutativeOps(MainOp);
    OpsVec.resize(ArgSize);
    unsigned NumLanes = VL.size();
    for (OperandDataVec &Ops : OpsVec)
      Ops.resize(NumLanes);
    for (unsigned Lane : seq<unsigned>(NumLanes)) {
      // Our tree has just 3 nodes: the root and two operands.
      // It is therefore trivial to get the APO. We only need to check the
      // opcode of V and whether the operand at OpIdx is the LHS or RHS
      // operand. The LHS operand of both add and sub is never attached to an
      // inversese operation in the linearized form, therefore its APO is
      // false. The RHS is true only if V is an inverse operation.

      // Since operand reordering is performed on groups of commutative
      // operations or alternating sequences (e.g., +, -), we can safely tell
      // the inverse operations by checking commutativity.
      auto *I = dyn_cast<Instruction>(VL[Lane]);
      if (!I && isa<PoisonValue>(VL[Lane])) {
        for (unsigned OpIdx : seq<unsigned>(ArgSize))
          OpsVec[OpIdx][Lane] = {Operands[OpIdx][Lane], true, false};
        continue;
      }
      bool IsInverseOperation = false;
      bool IsCopyable = S.isCopyableElement(VL[Lane]);
      if (IsCopyable) {
        // The value is a copyable element.
        IsInverseOperation =
            !isCommutative(MainOp, VL[Lane], /*IsCopyable=*/true);
      } else {
        assert(I && "Expected instruction");
        Instruction *SelectedOp = convertTo(I, S).first;
        // We cannot check commutativity by the converted instruction
        // (SelectedOp) because isCommutative also examines def-use
        // relationships.
        IsInverseOperation = !isCommutative(SelectedOp, I);
      }
      for (unsigned OpIdx : seq<unsigned>(ArgSize)) {
        bool APO = (OpIdx == 0) ? false : IsInverseOperation;
        Value *Op = Operands[OpIdx][Lane];
        OpsVec[OpIdx][Lane] = {Op, APO, false,
                               IsCopyable ? 0 : getRootUsersKey(I, Op)};
      }
    }
  }

  /// \returns the number of operands.
  unsigned getNumOperands() const { return ArgSize; }

  /// \returns the number of lanes.
  unsigned getNumLanes() const { return OpsVec[0].size(); }

  /// \returns the operand value at \p OpIdx and \p Lane.
  Value *getValue(unsigned OpIdx, unsigned Lane) const {
    return getData(OpIdx, Lane).V;
  }

  /// \returns true if the data structure is empty.
  bool empty() const { return OpsVec.empty(); }

  /// Clears the data.
  void clear() { OpsVec.clear(); }

  /// \Returns true if there are enough operands identical to \p Op to fill
  /// the whole vector (it is mixed with constants or loop invariant values).
  /// Note: This modifies the 'IsUsed' flag, so a cleanUsed() must follow.
  bool shouldBroadcast(Value *Op, unsigned OpIdx, unsigned Lane) {
    assert(Op == getValue(OpIdx, Lane) &&
           "Op is expected to be getValue(OpIdx, Lane).");
    // Small number of loads - try load matching.
    if (isa<LoadInst>(Op) && getNumLanes() == 2 && getNumOperands() == 2)
      return false;
    bool OpAPO = getData(OpIdx, Lane).APO;
    bool IsInvariant = L && L->isLoopInvariant(Op);
    unsigned Cnt = 0;
    for (unsigned Ln = 0, Lns = getNumLanes(); Ln != Lns; ++Ln) {
      if (Ln == Lane)
        continue;
      // This is set to true if we found a candidate for broadcast at Lane.
      bool FoundCandidate = false;
      for (unsigned OpI = 0, OpE = getNumOperands(); OpI != OpE; ++OpI) {
        OperandData &Data = getData(OpI, Ln);
        if (Data.APO != OpAPO || Data.IsUsed)
          continue;
        Value *OpILane = getValue(OpI, Lane);
        bool IsConstantOp = isa<Constant>(OpILane);
        // Consider the broadcast candidate if:
        // 1. Same value is found in one of the operands.
        if (Data.V == Op ||
            // 2. The operand in the given lane is not constant but there is a
            // constant operand in another lane (which can be moved to the
            // given lane). In this case we can represent it as a simple
            // permutation of constant and broadcast.
            (!IsConstantOp &&
             ((Lns > 2 && isa<Constant>(Data.V)) ||
              // 2.1. If we have only 2 lanes, need to check that value in the
              // next lane does not build same opcode sequence.
              (Lns == 2 &&
               !getSameOpcode({Op, getValue((OpI + 1) % OpE, Ln)}, TLI) &&
               isa<Constant>(Data.V)))) ||
            // 3. The operand in the current lane is loop invariant (can be
            // hoisted out) and another operand is also a loop invariant
            // (though not a constant). In this case the whole vector can be
            // hoisted out.
            // FIXME: need to teach the cost model about this case for better
            // estimation.
            (IsInvariant && !isa<Constant>(Data.V) &&
             !getSameOpcode({Op, Data.V}, TLI) && L->isLoopInvariant(Data.V))) {
          FoundCandidate = true;
          Data.IsUsed = Data.V == Op;
          if (Data.V == Op)
            ++Cnt;
          break;
        }
      }
      if (!FoundCandidate)
        return false;
    }
    return getNumLanes() == 2 || Cnt > 1;
  }

  /// Checks if there is at least single compatible operand in lanes other
  /// than \p Lane, compatible with the operand \p Op.
  bool canBeVectorized(Instruction *Op, unsigned OpIdx, unsigned Lane) const {
    assert(Op == getValue(OpIdx, Lane) &&
           "Op is expected to be getValue(OpIdx, Lane).");
    bool OpAPO = getData(OpIdx, Lane).APO;
    for (unsigned Ln = 0, Lns = getNumLanes(); Ln != Lns; ++Ln) {
      if (Ln == Lane)
        continue;
      if (any_of(seq<unsigned>(getNumOperands()), [&](unsigned OpI) {
            const OperandData &Data = getData(OpI, Ln);
            if (Data.APO != OpAPO || Data.IsUsed)
              return true;
            Value *OpILn = getValue(OpI, Ln);
            return (L && L->isLoopInvariant(OpILn)) ||
                   (getSameOpcode({Op, OpILn}, TLI) &&
                    allSameBlock({Op, OpILn}));
          }))
        return true;
    }
    return false;
  }

public:
  /// Initialize with all the operands of the instruction vector \p RootVL.
  VLOperands(ArrayRef<Value *> RootVL, ArrayRef<ValueList> Operands,
             const InstructionsState &S, const Loop *L,
             const LookAheadHeuristics::Context &LookAheadCtx,
             function_ref<bool(Instruction *)> AreAllUsersVectorized,
             int LookAheadDepth)
      : TLI(LookAheadCtx.TLI), LookAheadCtx(LookAheadCtx),
        AreAllUsersVectorized(AreAllUsersVectorized),
        LookAheadDepth(LookAheadDepth), L(L) {
    // Append all the operands of RootVL.
    appendOperands(RootVL, Operands, S);
  }

  /// Initialize with flattened operand columns of an associative node.
  /// ArgSize is taken from \p Operands, APO is always false.
  VLOperands(ArrayRef<ValueList> Operands, const Loop *L,
             const LookAheadHeuristics::Context &LookAheadCtx,
             function_ref<bool(Instruction *)> AreAllUsersVectorized,
             int LookAheadDepth)
      : TLI(LookAheadCtx.TLI), LookAheadCtx(LookAheadCtx),
        AreAllUsersVectorized(AreAllUsersVectorized),
        LookAheadDepth(LookAheadDepth), L(L) {
    assert(!Operands.empty() && "Expected at least one operand column");
    ArgSize = Operands.size();
    OpsVec.resize(ArgSize);
    unsigned NumLanes = Operands.front().size();
    for (auto [OpIdx, Ops] : enumerate(OpsVec)) {
      Ops.resize(NumLanes);
      for (unsigned Lane : seq<unsigned>(NumLanes))
        Ops[Lane] = OperandData(Operands[OpIdx][Lane], /*APO=*/false,
                                /*IsUsed=*/false);
    }
  }

  /// \Returns a value vector with the operands across all lanes for the
  /// opearnd at \p OpIdx.
  ValueList getVL(unsigned OpIdx) const {
    ValueList OpVL(OpsVec[OpIdx].size());
    assert(OpsVec[OpIdx].size() == getNumLanes() &&
           "Expected same num of lanes across all operands");
    for (unsigned Lane = 0, Lanes = getNumLanes(); Lane != Lanes; ++Lane)
      OpVL[Lane] = OpsVec[OpIdx][Lane].V;
    return OpVL;
  }

  // Performs operand reordering for 2 or more operands.
  // The original operands are in OrigOps[OpIdx][Lane].
  // The reordered operands are returned in 'SortedOps[OpIdx][Lane]'.
  void reorder() {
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

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  LLVM_DUMP_METHOD static StringRef getModeStr(ReorderingMode RMode) {
    switch (RMode) {
    case ReorderingMode::Load:
      return "Load";
    case ReorderingMode::Opcode:
      return "Opcode";
    case ReorderingMode::Constant:
      return "Constant";
    case ReorderingMode::Splat:
      return "Splat";
    case ReorderingMode::Failed:
      return "Failed";
    }
    llvm_unreachable("Unimplemented Reordering Type");
  }

  LLVM_DUMP_METHOD static raw_ostream &printMode(ReorderingMode RMode,
                                                 raw_ostream &OS) {
    return OS << getModeStr(RMode);
  }

  /// Debug print.
  LLVM_DUMP_METHOD static void dumpMode(ReorderingMode RMode) {
    printMode(RMode, dbgs());
  }

  LLVM_DUMP_METHOD raw_ostream &print(raw_ostream &OS) const {
    const unsigned Indent = 2;
    unsigned Cnt = 0;
    for (const OperandDataVec &OpDataVec : OpsVec) {
      OS << "Operand " << Cnt++ << "\n";
      for (const OperandData &OpData : OpDataVec) {
        OS.indent(Indent) << "{";
        if (Value *V = OpData.V)
          OS << *V;
        else
          OS << "null";
        OS << ", APO:" << OpData.APO << "}\n";
      }
      OS << "\n";
    }
    return OS;
  }

  /// Debug print.
  LLVM_DUMP_METHOD void dump() const { print(dbgs()); }
#endif
};
} // namespace

void slpvectorizer::reorderOperands(
    ArrayRef<Value *> RootVL, MutableArrayRef<SLPOperandList> Operands,
    const InstructionsState &S, const Loop *L,
    const LookAheadHeuristics::Context &LookAheadCtx,
    function_ref<bool(Instruction *)> AreAllUsersVectorized,
    int LookAheadDepth) {
  VLOperands Ops(RootVL, Operands, S, L, LookAheadCtx, AreAllUsersVectorized,
                 LookAheadDepth);
  Ops.reorder();
  Operands[0] = Ops.getVL(0);
  Operands[1] = Ops.getVL(1);
}

void slpvectorizer::reorderOperandColumns(
    MutableArrayRef<SLPOperandList> Operands, const Loop *L,
    const LookAheadHeuristics::Context &LookAheadCtx,
    function_ref<bool(Instruction *)> AreAllUsersVectorized,
    int LookAheadDepth) {
  VLOperands Ops(Operands, L, LookAheadCtx, AreAllUsersVectorized,
                 LookAheadDepth);
  Ops.reorder();
  for (unsigned I : seq<unsigned>(Operands.size()))
    Operands[I] = Ops.getVL(I);
}
