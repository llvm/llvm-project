//===- ValueLifetime.cpp - Value Lifetime Analysis ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Analysis/ValueLifetime.h"
#include "llvm/ADT/PostOrderIterator.h"

using namespace llvm;

ValueLifetime::ValueLifetime(Function &F, ArrayRef<Value *> Values) {
  if (Values.empty())
    return;
  SmallVector<BlockData> Blocks;
  Blocks.resize(F.getMaxBlockNumber(), BlockData{
                                           BitVector(Values.size()),
                                           // Initialize Kills with true
                                           BitVector(Values.size(), true),
                                       });

  // Iterate over defs to fill kills
  for (auto [I, V] : llvm::enumerate(Values)) {
    if (auto *Inst = dyn_cast<Instruction>(V))
      Blocks[Inst->getParent()->getNumber()].Kills.reset(I);
    else
      assert(isa<Argument>(V)); // Arguments have no block that kills them
  }

  // Iterate over uses to fill live blocks
  for (auto [I, V] : llvm::enumerate(Values)) {
    for (auto *U : V->users()) {
      // rewritePHIs splits PHIs with more than one incoming edge.
      // This analysis is written to yield the same results before and after
      // rewritePHIs. Such phis are handled as creating a use in the incoming
      // block, potentially from a back-edge.
      // Phis with one incoming edge mark the value live in the block of the
      // phi.
      if (auto *Phi = dyn_cast<PHINode>(U);
          Phi && Phi->getNumIncomingValues() > 1) {
        for (unsigned IV = 0; IV < Phi->getNumIncomingValues(); IV++) {
          if (Phi->getIncomingValue(IV) == V)
            Blocks[Phi->getIncomingBlock(IV)->getNumber()].Live.set(I);
        }
      }
      Blocks[cast<Instruction>(U)->getParent()->getNumber()].Live.set(I);
    }
  }

  // Propagate live information to predecessors.
  // Start with a post-order traversal, which handles everything but loops,
  // then switch to a worklist.
  SmallSetVector<BasicBlock *, 8> Worklist;
  auto handleBlock = [&Blocks, &Worklist](BasicBlock *B) {
    Worklist.remove(B);
    auto &BData = Blocks[B->getNumber()];
    BitVector LiveUp = BData.Live;
    LiveUp &= BData.Kills; // Mask out kills
    for (BasicBlock *P : llvm::predecessors(B)) {
      if (!LiveUp.subsetOf(Blocks[P->getNumber()].Live)) {
        Blocks[P->getNumber()].Live |= LiveUp;
        Worklist.insert(P);
      }
    }
  };

  PostOrderTraversal<Function *> POT(&F);
  for (BasicBlock *B : POT)
    handleBlock(B);
  while (!Worklist.empty())
    handleBlock(Worklist.pop_back_val());

  // Transpose to per-value information that is easier to check for
  // intersections later.
  for (auto [I, V] : llvm::enumerate(Values)) {
    BitVector Liveness(F.getMaxBlockNumber());
    for (auto BI : llvm::seq(Blocks.size())) {
      if (Blocks[BI].Live.test(I))
        Liveness.set(BI);
    }
    ValueLiveness[V] = Liveness;
  }
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
void ValueLifetime::dump() {
  dbgs() << "ValueLifetime:\n";
  for (auto &Entry : ValueLiveness) {
    Entry.first->dump();
    for (size_t I = 0; I < Entry.second.size(); I++) {
      if ((I % 8) == 0)
        dbgs() << " ";
      dbgs() << (Entry.second[I] ? "1" : "0");
    }
    dbgs() << "\n";
  }
}
#endif
