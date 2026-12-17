//===- SLPOperandReordering.h - SLP operand ordering ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPOPERANDREORDERING_H
#define LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPOPERANDREORDERING_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace llvm {
class DataLayout;
class Instruction;
class Loop;
class ScalarEvolution;
class TargetLibraryInfo;
class TargetTransformInfo;
class Value;
} // namespace llvm

namespace llvm::slpvectorizer {
class InstructionsState;
class SLPAnalysisCache;

/// A helper class used for scoring candidates for two consecutive lanes.
class LookAheadHeuristics {
public:
  /// Inputs shared by scores computed against the same vectorization tree.
  /// The callbacks query live tree state and must outlive the scorer.
  struct Context {
    const TargetLibraryInfo &TLI;
    const DataLayout &DL;
    ScalarEvolution &SE;
    const TargetTransformInfo &TTI;
    SLPAnalysisCache &Cache;
    function_ref<bool(const Value *)> IsVectorized;
    function_ref<bool(const Value *, const Value *)> ShareTreeEntry;
    bool ReVec;
  };

private:
  Context Ctx;
  int NumLanes; // Total number of lanes (aka vectorization factor).
  int MaxLevel; // The maximum recursion depth for accumulating score.

public:
  LookAheadHeuristics(const Context &Ctx, int NumLanes, int MaxLevel)
      : Ctx(Ctx), NumLanes(NumLanes), MaxLevel(MaxLevel) {}

  // The hard-coded scores listed here are not very important, though it shall
  // be higher for better matches to improve the resulting cost. When
  // computing the scores of matching one sub-tree with another, we are
  // basically counting the number of values that are matching. So even if all
  // scores are set to 1, we would still get a decent matching result.
  // However, sometimes we have to break ties. For example we may have to
  // choose between matching loads vs matching opcodes. This is what these
  // scores are helping us with: they provide the order of preference. Also,
  // this is important if the scalar is externally used or used in another
  // tree entry node in the different lane.

  /// Loads from consecutive memory addresses, e.g. load(A[i]), load(A[i+1]).
  static constexpr int ScoreConsecutiveLoads = 40;
  /// The same load multiple times. This should have a better score than
  /// `ScoreSplat` because it in x86 for a 2-lane vector we can represent it
  /// with `movddup (%reg), xmm0` which has a throughput of 0.5 versus 0.5 for
  /// a vector load and 1.0 for a broadcast.
  static constexpr int ScoreSplatLoads = 30;
  /// Loads from reversed memory addresses, e.g. load(A[i+1]), load(A[i]).
  static constexpr int ScoreReversedLoads = 30;
  /// A load candidate for masked gather.
  static constexpr int ScoreMaskedGatherCandidate = 10;
  /// ExtractElementInst from same vector and consecutive indexes.
  static constexpr int ScoreConsecutiveExtracts = 40;
  /// ExtractElementInst from same vector and reversed indices.
  static constexpr int ScoreReversedExtracts = 30;
  /// Constants.
  static constexpr int ScoreConstants = 15;
  /// Same constants.
  static constexpr int ScoreSameConstants = 17;
  /// Instructions with the same opcode.
  static constexpr int ScoreSameOpcode = 20;
  /// Instructions with alt opcodes (e.g, add + sub).
  static constexpr int ScoreAltOpcodes = 10;
  /// Identical instructions (a.k.a. splat or broadcast).
  static constexpr int ScoreSplat = 10;
  /// Matching with an undef is preferable to failing.
  static constexpr int ScoreUndef = 10;
  /// Score for failing to find a decent match.
  static constexpr int ScoreFail = 0;
  /// Score if all users are vectorized.
  static constexpr int ScoreAllUserVectorized = 10;

  /// \returns the score of placing \p V1 and \p V2 in consecutive lanes.
  /// \p U1 and \p U2 are the users of \p V1 and \p V2.
  /// Also checks whether \p V1 and \p V2 are compatible with the instructions
  /// in \p MainAltOps.
  int getShallowScore(Value *V1, Value *V2, Instruction *U1, Instruction *U2,
                      ArrayRef<Value *> MainAltOps) const;

  /// Go through the operands of \p LHS and \p RHS recursively until
  /// MaxLevel, and return the cumulative score. \p U1 and \p U2 are
  /// the users of \p LHS and \p RHS (that is \p LHS and \p RHS are operands
  /// of \p U1 and \p U2), except at the beginning of the recursion where
  /// these are set to nullptr.
  ///
  /// For example:
  /// \verbatim
  ///  A[0]  B[0]  A[1]  B[1]  C[0] D[0]  B[1] A[1]
  ///     \ /         \ /         \ /        \ /
  ///      +           +           +          +
  ///     G1          G2          G3         G4
  /// \endverbatim
  /// The getScoreAtLevelRec(G1, G2) function will try to match the nodes at
  /// each level recursively, accumulating the score. It starts from matching
  /// the additions at level 0, then moves on to the loads (level 1). The
  /// score of G1 and G2 is higher than G1 and G3, because {A[0],A[1]} and
  /// {B[0],B[1]} match with LookAheadHeuristics::ScoreConsecutiveLoads, while
  /// {A[0],C[0]} has a score of LookAheadHeuristics::ScoreFail.
  /// Please note that the order of the operands does not matter, as we
  /// evaluate the score of all profitable combinations of operands. In
  /// other words the score of G1 and G4 is the same as G1 and G2. This
  /// heuristic is based on ideas described in:
  ///   Look-ahead SLP: Auto-vectorization in the presence of commutative
  ///   operations, CGO 2018 by Vasileios Porpodas, Rodrigo C. O. Rocha,
  ///   Luís F. W. Góes
  int getScoreAtLevelRec(Value *LHS, Value *RHS, Instruction *U1,
                         Instruction *U2, int CurrLevel,
                         ArrayRef<Value *> MainAltOps) const;
};

using SLPOperandList = SmallVector<Value *, 8>;

/// Reorders the first two operand columns of an instruction bundle.
void reorderOperands(ArrayRef<Value *> RootVL,
                     MutableArrayRef<SLPOperandList> Operands,
                     const InstructionsState &S, const Loop *L,
                     const LookAheadHeuristics::Context &LookAheadCtx,
                     function_ref<bool(Instruction *)> AreAllUsersVectorized,
                     int LookAheadDepth);

/// Reorders all flattened columns of an associative node.
void reorderOperandColumns(
    MutableArrayRef<SLPOperandList> Operands, const Loop *L,
    const LookAheadHeuristics::Context &LookAheadCtx,
    function_ref<bool(Instruction *)> AreAllUsersVectorized,
    int LookAheadDepth);

} // namespace llvm::slpvectorizer

#endif // LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPOPERANDREORDERING_H
