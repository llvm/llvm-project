//===- ValueLifetime.h - Value Lifetime Analysis ---------------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_ANALYSIS_VALUELIFETIME_H
#define LLVM_ANALYSIS_VALUELIFETIME_H

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"

namespace llvm {

class Function;
class Value;

// Compute live ranges of SSA values and answer if the live range of two SSA
// values is guaranteed to not overlap.
//
// The analysis is coarse and works on a basic-block level, so it either returns
// that two values do not overlap or that they may overlap, but it does not
// guarantee that their lifetimes actually overlap.
// This seems to be good enough for most cases to reduce the frame size and is
// cheaper to compute.
//
// For an analyzed value, the liveness bitmap contains for each block
//   1 if the value is live in a block or
//   0 if the value is not live in a block.
// For a block, the kill bitmap contains for each value
//   1 if the block defines a value and therefore kills its lifetime
//   0 otherwise.
// The analysis starts from the bottom and propagates liveness upwards in the
// control-flow-graph to the entry-block.
// During propagation,
//   a use of a value makes that value live in the block and blocks upwards,
//   a store of a value makes that value dead in blocks upwards (taking
//   precedence).
//
// The liveness map is initialized with blocks that use a value.
class ValueLifetime {
  struct BlockData {
    // One bit per value, 1=live, 0=dead in this block.
    BitVector Live;
    // The values that are defined (and therefore their lifetime is killed) in
    // this block. 0=killed (so that masking with kills, resets the bits)
    BitVector Kills;
  };

  // For each value, the blocks in which it is live.
  // This is the "transposed" form of BlockData.Live.
  DenseMap<Value *, BitVector> ValueLiveness;

public:
  LLVM_ABI ValueLifetime(Function &F, ArrayRef<Value *> Values);

  // Returns true if A and B may be live simultaneously or false if they are
  // guaranteed to have disjoint lifetimes.
  bool lifetimeIntersects(Value *A, Value *B) {
    return ValueLiveness.at(A).anyCommon(ValueLiveness.at(B));
  }

  // Returns a bitmap that contains 1 for each basic block the value is live in.
  // Indexed by basic block number.
  BitVector &liveInBlocks(Value *V) {
    return ValueLiveness.at(V);
  }

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  void dump();
#endif
};

} // end namespace llvm

#endif // LLVM_ANALYSIS_VALUELIFETIME_H
