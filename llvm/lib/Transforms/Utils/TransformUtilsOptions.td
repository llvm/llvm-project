//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/Option/LibraryOptions.td"

def TransformUtilsOptions : OptionsStruct;

// SimplifyCFG.cpp
defm : ValueField<"hoist-loads-stores-with-cond-faulting-threshold", "unsigned", "6",
  "Control the maximal conditional load/store that we are willing to speculatively execute to eliminate conditional branch (default = 6)">;
defm : ValueField<"max-jump-threading-live-blocks", "unsigned", "24",
  "Limit number of blocks a define in a threaded block is allowed to be live in">;
defm : ValueField<"max-speculation-depth", "unsigned", "10",
  "Limit maximum recursion depth when calculating costs of speculatively executed instructions">;
defm : ValueField<"max-switch-cases-per-result", "unsigned", "16",
  "Limit cases to analyze when converting a switch to select">;
// Chosen as 2 so as to be cheap, but still to have enough power to fold
// a select, so the "clamp" idiom (of a min followed by a max) will be caught.
// To catch this, we need to fold a compare and a select, hence '2' being the
// minimum reasonable default.
defm : ValueField<"phi-node-folding-threshold", "unsigned", "2",
  "Control the amount of phi node folding to perform (default = 2)">;
defm : ValueField<"simplifycfg-branch-fold-common-dest-vector-multiplier", "unsigned", "2",
  "Multiplier to apply to threshold when determining whether or not to fold branch to common destination when vector operations are present">;
// Two is chosen to allow one negation and a logical combine.
defm : ValueField<"simplifycfg-branch-fold-threshold", "unsigned", "2",
  "Maximum cost of combining conditions when folding branches">;
defm : BoolField<"simplifycfg-hoist-common", "true",
  "Hoist common instructions up to the parent block">;
defm : ValueField<"simplifycfg-hoist-common-skip-limit", "unsigned", "20",
  "Allow reordering across at most this many instructions when hoisting">;
defm : BoolField<"simplifycfg-hoist-cond-stores", "true",
  "Hoist conditional stores if an unconditional store precedes">;
defm : BoolField<"simplifycfg-hoist-loads-with-cond-faulting", "true",
  "Hoist loads if the target supports conditional faulting">;
defm : BoolField<"simplifycfg-hoist-stores-with-cond-faulting", "true",
  "Hoist stores if the target supports conditional faulting">;
defm : ValueField<"simplifycfg-max-loop-header-threading-search", "unsigned", "1024",
  "Limit number of blocks searched to prove that threading through a loop header keeps the loop canonical">;
defm : ValueField<"simplifycfg-max-small-block-size", "int", "10",
  "Max size of a block which is still considered small enough to thread through">;
defm : BoolField<"simplifycfg-merge-compatible-invokes", "true",
  "Allow SimplifyCFG to merge invokes together when appropriate">;
defm : BoolField<"simplifycfg-merge-cond-stores", "true",
  "Hoist conditional stores even if an unconditional store does not precede - hoist multiple conditional stores into a single predicated store">;
defm : BoolField<"simplifycfg-merge-cond-stores-aggressively", "false",
  "When merging conditional stores, do so even if the resultant basic blocks are unlikely to be if-converted as a result">;
defm : BoolField<"simplifycfg-sink-common", "true",
  "Sink common instructions down to the end block">;
defm : BoolField<"speculate-one-expensive-inst", "true",
  "Allow exactly one expensive instruction to be speculatively executed">;
defm : ValueField<"two-entry-phi-node-folding-threshold", "unsigned", "4",
  "Control the maximal total instruction cost that we are willing to speculatively execute to fold a 2-entry PHI node into a select (default = 4)">;
