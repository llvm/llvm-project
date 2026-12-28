//===- SLPReductionUtils.h - SLP reduction match helpers -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Internal header used by SLPVectorizer.cpp. It declares free reduction
// pattern-match helpers that do not depend on BoUpSLP or any other SLP-private
// type.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPREDUCTIONUTILS_H
#define LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPREDUCTIONUTILS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/TargetTransformInfo.h"

namespace llvm {
class AssumptionCache;
class BasicBlock;
class DataLayout;
class DominatorTree;
class FastMathFlags;
class IRBuilderBase;
class Instruction;
class LoopInfo;
class PHINode;
class ScalarEvolution;
class Type;
class Value;
enum class RecurKind;
} // namespace llvm

namespace llvm::slpvectorizer {

struct NarrowedLeafInfo;

/// The result of matching a boolean bitmask reduction over narrowed leaves.
enum class BoolBitmask {
  None,     // not a boolean bitmask reduction
  NoMask,   // bitmask; the absorbed masks are redundant
  NeedMask, // bitmask; the absorbed masks must be applied before the zero test
};

/// \returns the wide leaf type if the logical and/or reduction \p RdxKind
/// with the i1 root type \p RootTy and the leaf type \p LeafTy is a
/// booleanized reduction (performed in the wide leaf type, bit 0 of the
/// result is the final value), nullptr otherwise.
Type *getBoolReduxWideTy(RecurKind RdxKind, Type *RootTy, Type *LeafTy);

/// \returns the BoolBitmask match if the or-reduction of the narrowed leaves
/// packs each boolean (0 or 1 after masking) leaf into its own bit position
/// 0..N-1, i.e. it is a bitcast of the per-lane zero tests to an iN integer;
/// BoolBitmask::None otherwise.
BoolBitmask isBoolBitmaskRdx(
    RecurKind RdxKind,
    const SmallDenseMap<Value *, NarrowedLeafInfo> &NarrowedLeafShifts,
    const DataLayout &DL);

/// Matches \p V as the zero-extended fields, placed one after another from the
/// lowest bit and filling \p V completely. The instructions are looked through
/// up to \p MaxDepth. Appends the fields in the order of their positions to
/// \p Fields and the instructions of the pack to \p Chain.
bool matchPackedFields(Value *V, unsigned MaxDepth,
                       SmallVectorImpl<Value *> &Fields,
                       SmallVectorImpl<Instruction *> &Chain);

/// \returns the first operand of \p I that does not match \p Phi. If
/// the operand is not an instruction, returns nullptr.
Instruction *getNonPhiOperand(Instruction *I, PHINode *Phi);

/// \returns true if \p I is a candidate instruction for reduction
/// vectorization.
bool isReductionCandidate(Instruction *I);

/// Checks if select(C, X, Y) can be reduced as or(select(C, X, 0), Y) for a
/// fixed compare operand. The conditions of the zero-terminated chain Y must
/// be false and non-poison when C is true. Inspect up to \p MaxDepth selects.
/// If \p RequireNonUndef, also requires the compare operand not to be undef.
bool isOrLikeSelect(Instruction *I, const DataLayout &DL, unsigned MaxDepth,
                    bool RequireNonUndef = false,
                    AssumptionCache *AC = nullptr);

/// Checks if freezing \p UnfrozenCmpOps only in the emitted vector code is
/// safe: every candidate in \p Candidates must be a unique single-use select
/// in \p ChainBB (except \p Root) whose compare has no external users.
bool canFreezeOrLikeChain(const Value *Root, const BasicBlock *ChainBB,
                          ArrayRef<Value *> Candidates,
                          const SmallPtrSetImpl<Instruction *> &Visited,
                          ArrayRef<Value *> UnfrozenCmpOps);

/// Checks if the reduction, rooted at \p Root, reduces the loop accumulators,
/// whose updates are the same expressions \p Shape in the same block, loading
/// from consecutive addresses at each position. Such a reduction vectorizes
/// along its own reduced values without gathers, while a tree across several
/// such reductions transposes them. The different update expressions may form
/// the nodes, which the other reductions, sharing them, cannot reuse. An empty
/// \p Shape is set to the expressions of \p Root, \p Accs collects the
/// accumulators.
bool isReductionOfConsecutiveAccumulators(Instruction *Root, const LoopInfo &LI,
                                          const DataLayout &DL,
                                          ScalarEvolution &SE,
                                          unsigned MaxDepth,
                                          SmallVectorImpl<unsigned> &Shape,
                                          SmallPtrSetImpl<PHINode *> &Accs);

/// Emits the booleanized logical and/or reduction of \p Vec with the i1 root
/// \p Root as trunc+bitcast+cmp (all-ones comparison for And, zero for Or) if
/// it is cheaper than the wide reduction plus the result trunc. \returns the
/// i1 result or nullptr if the wide reduction form is cheaper.
Value *tryEmitBoolReduxBitcastCmp(IRBuilderBase &Builder,
                                  const TargetTransformInfo &TTI,
                                  RecurKind RdxKind, Value *Vec,
                                  const Value *Root, FastMathFlags FMF,
                                  TargetTransformInfo::TargetCostKind CostKind);

/// Try to get a reduction instruction from phi node \p P in block \p ParentBB,
/// considering incoming values from \p ParentBB or the containing loop latch.
/// \returns a candidate reduction value, or nullptr if none.
Instruction *getReductionInstr(const DominatorTree *DT, PHINode *P,
                               BasicBlock *ParentBB, LoopInfo *LI);

/// Gets recurrence kind from the specified value.
RecurKind getRdxKind(Value *V);

/// Matches \p Inst as a horizontal reduction (associative with and without
/// flattened links, then ordered LHS/RHS chains) and invokes \p Reduce on
/// each matched candidate.
template <typename ReductionT, typename VectorizerT, typename ReduceFn>
Value *tryToReduce(ReductionT &HorRdx, VectorizerT &R, Instruction *Inst,
                   ReduceFn &&Reduce) {
  if (R.isAnalyzedReductionRoot(Inst) || !isReductionCandidate(Inst))
    return nullptr;
  Value *Res = nullptr;
  if (HorRdx.matchAssociativeReduction(R, Inst)) {
    Value *Red = Reduce(HorRdx, /*KeepInnerRoots=*/false);
    // The chain with flattened links produced no vector part: retry with
    // them as leaves, they may be vectorizable on their own.
    if (!Red && !R.isAnalyzedReductionRoot(Inst) &&
        HorRdx.hasFlattenedLinks()) {
      const bool KeepInnerRoots = HorRdx.hasUnfrozenOrLikeCmpOps();
      if (HorRdx.matchAssociativeReduction(R, Inst, /*FlattenLinks=*/false))
        Red = Reduce(HorRdx, KeepInnerRoots);
    }
    if (Red) {
      if (Red != Inst)
        return Red;
      Res = Red;
    }
  }
  if (ReductionT::isSupportedOrderedReductionOp(Inst)) {
    for (bool MatchLHS : {true, false}) {
      if (!HorRdx.matchOrderedReduction(R, Inst, MatchLHS))
        continue;
      if (Value *Red = Reduce(HorRdx, /*KeepInnerRoots=*/false)) {
        if (Red != Inst)
          return Red;
        Res = Red;
      }
    }
  }
  return Res;
}

template <typename ReductionT, typename VectorizerT>
Value *tryToReduce(ReductionT &HorRdx, VectorizerT &R, Instruction *Inst,
                   bool IsSeedRoot) {
  return tryToReduce(HorRdx, R, Inst,
                     [&](ReductionT &Rdx, bool KeepInnerRoots) {
                       return Rdx.tryToReduce(R, IsSeedRoot, KeepInnerRoots);
                     });
}

} // namespace llvm::slpvectorizer

#endif // LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPREDUCTIONUTILS_H
