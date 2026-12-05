//===- SLPVectorizer.h ------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// This pass implements the Bottom Up SLP vectorizer. It detects consecutive
// stores that can be put together into vector-stores. Next, it attempts to
// construct vectorizable tree using the use-def chains. If a profitable tree
// was found, the SLP vectorizer performs vectorization on the tree.
//
// The pass is inspired by the work described in the paper:
//  "Loop-Aware SLP in GCC" by Ira Rosen, Dorit Nuzman, Ayal Zaks.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_VECTORIZE_SLPVECTORIZER_H
#define LLVM_TRANSFORMS_VECTORIZE_SLPVECTORIZER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/PassManager.h"
namespace llvm {

class AAResults;
class AssumptionCache;
class BasicBlock;
class DataLayout;
class DemandedBits;
class DominatorTree;
class Function;
class GetElementPtrInst;
class InsertElementInst;
class InsertValueInst;
class Instruction;
class InstructionCost;
class LoopInfo;
class OptimizationRemarkEmitter;
class PHINode;
class ScalarEvolution;
class StoreInst;
class TargetLibraryInfo;
class TargetTransformInfo;
class Value;
struct VectorizeOptions;
class WeakTrackingVH;

/// A private "module" namespace for types and utilities used by this pass.
/// These are implementation details and should not be used by clients.
namespace slpvectorizer {

class BoUpSLP;

} // end namespace slpvectorizer

struct SLPVectorizerPass : public OptionalPassInfoMixin<SLPVectorizerPass> {
  using StoreList = SmallVector<StoreInst *, 8>;
  using StoreListMap = MapVector<Value *, StoreList>;
  using GEPList = SmallVector<GetElementPtrInst *, 8>;
  using GEPListMap = MapVector<Value *, GEPList>;
  using InstSetVector = SmallSetVector<Instruction *, 8>;

  const VectorizeOptions *Opts = nullptr;
  ScalarEvolution *SE = nullptr;
  TargetTransformInfo *TTI = nullptr;
  TargetLibraryInfo *TLI = nullptr;
  AAResults *AA = nullptr;
  LoopInfo *LI = nullptr;
  DominatorTree *DT = nullptr;
  AssumptionCache *AC = nullptr;
  DemandedBits *DB = nullptr;
  const DataLayout *DL = nullptr;

public:
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);

  // Glue for old PM.
  LLVM_ABI bool runImpl(Function &F, ScalarEvolution *SE_,
                        TargetTransformInfo *TTI_, TargetLibraryInfo *TLI_,
                        AAResults *AA_, LoopInfo *LI_, DominatorTree *DT_,
                        AssumptionCache *AC_, DemandedBits *DB_,
                        OptimizationRemarkEmitter *ORE_);

private:
  /// Collect store and getelementptr instructions and organize them
  /// according to the underlying object of their pointer operands. We sort the
  /// instructions by their underlying objects to reduce the cost of
  /// consecutive access queries.
  ///
  /// TODO: We can further reduce this cost if we flush the chain creation
  ///       every time we run into a memory barrier.
  void collectSeedInstructions(BasicBlock *BB);

  /// Try to vectorize a list of operands.
  /// \param MaxVFOnly Vectorize only using maximal allowed register size.
  /// \param StandaloneSeeds \p VL are the standalone seeds: the vector factor
  /// is limited by a single register and the windows, overlapping with the
  /// rejected ones, are not retried.
  /// \returns true if a value was vectorized.
  bool tryToVectorizeList(ArrayRef<Value *> VL, slpvectorizer::BoUpSLP &R,
                          bool MaxVFOnly = false, bool StandaloneSeeds = false);

  /// Try to vectorize \p VL by walking its user chain downward (toward the
  /// sinks) as far as it stays isomorphic (same opcode, type and parent
  /// block), and rerooting the tree at the deepest list along that chain that
  /// vectorizes. Falls back to vectorizing \p VL itself, so it is a superset
  /// of a plain bottom-up tryToVectorizeList(VL) attempt.
  /// \returns true if any list along the chain was vectorized.
  bool tryToVectorizeListDownwards(ArrayRef<Value *> VL,
                                   slpvectorizer::BoUpSLP &R,
                                   bool MaxVFOnly = false);

  /// Try to vectorize a chain that may start at the operands of \p I.
  bool tryToVectorize(Instruction *I, slpvectorizer::BoUpSLP &R,
                      SmallSetVector<Instruction *, 8> &FMACandidates,
                      bool AllowFMACandidates = false);

  /// Try to vectorize chains that may start at the operands of
  /// instructions in \p Insts.
  bool tryToVectorize(ArrayRef<WeakTrackingVH> Insts, slpvectorizer::BoUpSLP &R,
                      SmallSetVector<Instruction *, 8> &FMACandidates);

  /// Vectorize the store instructions collected in Stores.
  bool vectorizeStoreChains(slpvectorizer::BoUpSLP &R);

  /// Vectorize the poor-throughput instruction groups of \p BB that the store
  /// chains cannot cover completely.
  bool vectorizeSplitStorePoorThroughputSeeds(BasicBlock *BB,
                                              slpvectorizer::BoUpSLP &R);

  /// Try to vectorize the poor-throughput instructions \p Candidates as the
  /// standalone seeds. If \p Filter is provided, only the groups accepted by
  /// it are tried.
  bool vectorizePoorThroughputSeeds(
      ArrayRef<Instruction *> Candidates, slpvectorizer::BoUpSLP &R,
      function_ref<bool(ArrayRef<Value *>)> Filter = nullptr);

  /// Try to vectorize the standalone seeds \p Seeds in the groups of the
  /// compatible instructions, \p IsLessGroup orders the groups. If \p Filter
  /// is provided, only the groups accepted by it are tried.
  bool vectorizeSeeds(SmallVectorImpl<Value *> &Seeds,
                      function_ref<bool(Value *, Value *)> IsLessGroup,
                      slpvectorizer::BoUpSLP &R,
                      function_ref<bool(ArrayRef<Value *>)> Filter = nullptr);

  /// Try to vectorize the instructions with the single user in \p BB as the
  /// standalone seeds.
  bool vectorizeOnceUsedSeeds(BasicBlock *BB, slpvectorizer::BoUpSLP &R);

  /// Vectorize the index computations of the getelementptr instructions
  /// collected in GEPs.
  bool vectorizeGEPIndices(BasicBlock *BB, slpvectorizer::BoUpSLP &R);

  /// Try to find horizontal reduction or otherwise, collect instructions
  /// for postponed vectorization attempts.
  /// \a P if not null designates phi node the reduction is fed into
  /// (with reduction operators \a Root or one of its operands, in a basic block
  /// \a BB).
  /// \returns true if a horizontal reduction was matched and reduced.
  /// \returns false if \a V is null or not an instruction,
  /// or a horizontal reduction was not matched or not possible.
  bool vectorizeHorReduction(PHINode *P, Instruction *Root, BasicBlock *BB,
                             slpvectorizer::BoUpSLP &R,
                             SmallVectorImpl<WeakTrackingVH> &PostponedInsts);

  /// Tries to vectorize the horizontal reductions, rooted at the seed values
  /// \p Vals (or at the incoming values of the non-header PHI nodes in \p
  /// Vals), before the seeds themselves, if they are the reductions of the
  /// loop accumulators, vectorizable along their own reduced values.
  /// \returns true if any reduction was vectorized.
  bool vectorizeSeedReductions(ArrayRef<Value *> Vals,
                               slpvectorizer::BoUpSLP &R);

  /// Make an attempt to vectorize reduction and then try to vectorize
  /// postponed binary operations.
  /// \returns true on any successfull vectorization.
  bool
  vectorizeRootInstruction(PHINode *P, Instruction *Root, BasicBlock *BB,
                           slpvectorizer::BoUpSLP &R,
                           SmallSetVector<Instruction *, 8> &FMACandidates);

  /// Try to vectorize trees that start at insertvalue instructions.
  bool vectorizeInsertValueInst(InsertValueInst *IVI, BasicBlock *BB,
                                slpvectorizer::BoUpSLP &R, bool MaxVFOnly);

  /// Try to vectorize trees that start at insertelement instructions.
  bool vectorizeInsertElementInst(InsertElementInst *IEI, BasicBlock *BB,
                                  slpvectorizer::BoUpSLP &R, bool MaxVFOnly);

  /// Tries to vectorize \p CmpInts. \Returns true on success.
  template <typename ItT>
  bool vectorizeCmpInsts(iterator_range<ItT> CmpInsts, BasicBlock *BB,
                         slpvectorizer::BoUpSLP &R,
                         SmallSetVector<Instruction *, 8> &FMACandidates);

  /// Tries to vectorize the operand chains of the non-vectorizable
  /// instructions in \p Insts.
  template <typename ItT>
  bool vectorizeNonVectorizableInsts(
      iterator_range<ItT> Insts, BasicBlock *BB, slpvectorizer::BoUpSLP &R,
      SmallSetVector<Instruction *, 8> &FMACandidates);

  /// Tries to vectorize constructs started from InsertValueInst or
  /// InsertElementInst instructions.
  bool vectorizeInserts(InstSetVector &Instructions, BasicBlock *BB,
                        slpvectorizer::BoUpSLP &R,
                        SmallSetVector<Instruction *, 8> &FMACandidates);

  /// Scan the basic block and look for patterns that are likely to start
  /// a vectorization chain. The FMA candidates are collected in
  /// \p FMACandidates for the retry after all the blocks of the function.
  bool vectorizeChainsInBlock(BasicBlock *BB, slpvectorizer::BoUpSLP &R,
                              SmallSetVector<Instruction *, 8> &FMACandidates);

  std::optional<bool> vectorizeStoreChain(ArrayRef<Value *> Chain,
                                          slpvectorizer::BoUpSLP &R,
                                          unsigned Idx, unsigned MinVF,
                                          unsigned &Size);

  /// Single vectorization attempt for a store chain. \p vectorizeStoreChain
  /// wraps this to retry once with runtime alias checks enabled when the
  /// normal attempt is blocked only by runtime-checkable may-alias
  /// dependencies. If \p PriceSplittable is true and the stored values can be
  /// split, the tree is not vectorized and \p UnsplitCost gets its cost. The
  /// tree with the split stored values is vectorized only if it is cheaper
  /// than \p UnsplitCost.
  std::optional<bool>
  vectorizeStoreChainImpl(ArrayRef<Value *> Chain, slpvectorizer::BoUpSLP &R,
                          unsigned Idx, unsigned MinVF, unsigned &Size,
                          bool PriceSplittable, InstructionCost &UnsplitCost);

  bool vectorizeStores(
      ArrayRef<StoreInst *> Stores, slpvectorizer::BoUpSLP &R,
      DenseSet<std::tuple<Value *, Value *, Value *, Value *, unsigned>>
          &Visited,
      bool AllowMaskedStores = true);

  /// Set by runImpl() when runtime alias check versioning changed the CFG, so
  /// run() can drop CFG-analysis preservation only when necessary.
  bool CFGChanged = false;

  /// The store instructions in a basic block organized by base pointer.
  StoreListMap Stores;

  /// The getelementptr instructions in a basic block organized by base pointer.
  GEPListMap GEPs;
};

} // end namespace llvm

#endif // LLVM_TRANSFORMS_VECTORIZE_SLPVECTORIZER_H
