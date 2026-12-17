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
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/TypeSize.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <optional>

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
