//===- SLPSESERegion.h - SLP SESE region model -----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Read-only model of an acyclic single-entry single-exit (SESE) region for
// cross-block and masked vectorization without modifying the scalar IR.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPSESEREGION_H
#define LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPSESEREGION_H

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/InstructionCost.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace llvm {
class BasicBlock;
class DominatorTree;
class IRBuilderBase;
class Instruction;
class LLVMContext;
class LoopInfo;
class Type;
class Value;
} // namespace llvm

namespace llvm::slpvectorizer {

/// Vectorized i1 mask built from leaf values, optional per-lane inversion, and
/// logical AND/OR selects.
struct SESELaneMaskExpr {
  struct Node {
    enum NodeKind : uint8_t { Leaf, LogicalAnd, LogicalOr };
    NodeKind Kind = Leaf;
    unsigned LeafIdx = 0;
    APInt InvertBits;
    unsigned LHS = 0;
    unsigned RHS = 0;

    bool operator==(const Node &Other) const {
      return Kind == Other.Kind && LeafIdx == Other.LeafIdx &&
             LHS == Other.LHS && RHS == Other.RHS &&
             (Kind != Leaf ||
              (InvertBits.getBitWidth() == Other.InvertBits.getBitWidth() &&
               InvertBits == Other.InvertBits));
    }
  };

  SmallVector<Node> Nodes;
  SmallVector<SmallVector<Value *>> LeafValues;

  bool isAllTrue() const { return Nodes.empty(); }
  unsigned getNumLeaves() const { return LeafValues.size(); }

  bool operator==(const SESELaneMaskExpr &Other) const {
    return Nodes == Other.Nodes && LeafValues == Other.LeafValues;
  }

  /// Returns the vector cost of the mask combinators for \p MaskTy.
  LLVM_ABI_FOR_TEST InstructionCost
  getCost(Type *MaskTy, const TargetTransformInfo &TTI,
          TargetTransformInfo::TargetCostKind CostKind) const;

  /// Emits the vector i1 mask from \p LeafVecs at \p Builder's insert point.
  LLVM_ABI_FOR_TEST Value *emit(ArrayRef<Value *> LeafVecs,
                                IRBuilderBase &Builder) const;
};

/// Returns true if \p Ptr dominates \p InsertPt or can be rebuilt there from a
/// short GEP chain. When \p Leaves is non-null, appends the dominating leaf
/// values used to materialize \p Ptr on success.
LLVM_ABI_FOR_TEST bool
canMaterializeSESEPointerAt(Value *Ptr, const Instruction *InsertPt,
                            const DominatorTree &DT,
                            SmallVectorImpl<Value *> *Leaves = nullptr);

/// Rebuilds \p Ptr at \p Builder's insert point if it does not dominate
/// \p InsertPt, dropping no-wrap flags when \p IsConditional is true.
LLVM_ABI_FOR_TEST Value *materializeSESEPointerAt(Value *Ptr,
                                                  const Instruction *InsertPt,
                                                  bool IsConditional,
                                                  const DominatorTree &DT,
                                                  IRBuilderBase &Builder);

/// Acyclic SESE region (Entry, Exit) within a single loop level.
class SLPSESERegion {
public:
  /// Builds the minimal acyclic SESE region covering \p Roots within one loop
  /// level, or returns nullptr if no valid region exists.
  LLVM_ABI_FOR_TEST static std::unique_ptr<SLPSESERegion>
  build(ArrayRef<Value *> Roots, const DominatorTree &DT, const LoopInfo &LI,
        function_ref<bool(const BasicBlock *)> IsExcludedBlock = nullptr);

  BasicBlock *getEntry() const { return Blocks.front(); }
  BasicBlock *getExit() const { return Blocks.back(); }
  ArrayRef<BasicBlock *> getBlocks() const { return Blocks; }

  bool contains(const BasicBlock *BB) const {
    return BlockIndices.contains(BB);
  }
  bool hasConditionalBlocks() const { return HasConditionalBlocks; }

  /// Returns true if \p BB runs on every path from Entry to Exit.
  bool isControlEquivalentToEntry(const BasicBlock *BB) const {
    auto It = BlockIndices.find(BB);
    return It != BlockIndices.end() &&
           (PostDom[0] & (uint64_t(1) << It->second)) != 0;
  }

  /// Returns true if \p BB is inside this region and not guaranteed to execute
  /// with Entry.
  bool isConditionalBlock(const BasicBlock *BB) const {
    auto It = BlockIndices.find(BB);
    return It != BlockIndices.end() && BlockMask[It->second] != TruePredIdx;
  }

  /// Returns true if any instruction in \p VL is in a conditional block.
  LLVM_ABI_FOR_TEST bool hasConditionalLane(ArrayRef<Value *> VL) const;

  /// Returns true if \p VL has instructions, all inside this region and not all
  /// in Entry.
  LLVM_ABI_FOR_TEST bool containsNonEntryInsts(ArrayRef<Value *> VL) const;

  /// Returns true if \p A may execute before \p B in this region.
  LLVM_ABI_FOR_TEST bool canExecuteBefore(const Instruction *A,
                                          const Instruction *B) const;

  /// Returns true if \p Other may execute between \p InsertPt in Entry and
  /// \p Inst in this region.
  LLVM_ABI_FOR_TEST bool canExecuteBetween(const Instruction *InsertPt,
                                           const Instruction *Inst,
                                           const Instruction *Other) const;

  /// Returns true if an execution barrier may run between \p InsertPt in Entry
  /// and \p Inst in this region.
  LLVM_ABI_FOR_TEST bool
  hasExecutionBarrierBetween(const Instruction *InsertPt,
                             const Instruction *Inst) const;

  /// Builds the per-lane block mask expression for \p VL.
  LLVM_ABI_FOR_TEST std::optional<SESELaneMaskExpr>
  buildBlockLaneMask(ArrayRef<Value *> VL, LLVMContext &Ctx) const;

private:
  static constexpr unsigned MaxBlocks = 64;
  static constexpr unsigned MaxMaskDepth = 4;
  static constexpr unsigned TruePredIdx = 0;
  static constexpr unsigned FalsePredIdx = 1;

  struct PredicateExpr {
    enum PredKind : uint8_t { True, False, Cond, LogicalAnd, LogicalOr };
    PredKind Kind = True;
    bool Inverted = false;
    Value *Condition = nullptr;
    unsigned LHS = 0;
    unsigned RHS = 0;

    PredicateExpr(PredKind Kind = True, bool Inverted = false,
                  Value *Condition = nullptr, unsigned LHS = 0,
                  unsigned RHS = 0)
        : Kind(Kind), Inverted(Inverted), Condition(Condition), LHS(LHS),
          RHS(RHS) {}

    bool operator==(const PredicateExpr &Other) const {
      return Kind == Other.Kind && Inverted == Other.Inverted &&
             Condition == Other.Condition && LHS == Other.LHS &&
             RHS == Other.RHS;
    }
  };

  unsigned getBlockIndex(const BasicBlock *BB) const {
    return BlockIndices.at(BB);
  }
  bool canReach(const BasicBlock *From, const BasicBlock *To) const {
    return (ReachableFrom[getBlockIndex(From)] &
            (uint64_t(1) << getBlockIndex(To))) != 0;
  }

  unsigned internPredicate(PredicateExpr Expr);
  unsigned makeCond(Value *V, bool Inverted);
  bool isComplementPred(unsigned LHS, unsigned RHS) const;
  unsigned makeLogicalOp(PredicateExpr::PredKind Kind, unsigned LHS,
                         unsigned RHS);
  unsigned getEdgeMask(unsigned SrcIdx, unsigned DstIdx);
  std::optional<SESELaneMaskExpr> buildLaneMask(ArrayRef<unsigned> LanePreds,
                                                LLVMContext &Ctx) const;

  SmallVector<BasicBlock *> Blocks;
  SmallDenseMap<const BasicBlock *, unsigned, 16> BlockIndices;
  SmallVector<uint64_t> ReachableFrom;
  SmallVector<uint64_t> PostDom;
  uint64_t BlockHasBarrier = 0;
  SmallVector<PredicateExpr> Predicates;
  SmallVector<unsigned> BlockMask;
  bool HasConditionalBlocks = false;
};

} // namespace llvm::slpvectorizer

#endif // LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPSESEREGION_H
