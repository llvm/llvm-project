//===-- StaticLoopChunker.h - Static loop scheduling -------------- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Static scheduling for callback-based worksharing loops.
// Define ASSERT(Condition, Message) before including this header.
//
//===----------------------------------------------------------------------===//

#ifndef OMPTARGET_STATIC_LOOP_CHUNKER_H
#define OMPTARGET_STATIC_LOOP_CHUNKER_H

#include <stdint.h>

#ifndef ASSERT
#error "Define ASSERT(Condition, Message) before including this header"
#endif

namespace ompx {

/// Static loop scheduling with explicit thread and block IDs and dimensions.
/// A block is a scheduling group of threads. The caller supplies the number of
/// participating blocks and threads and their zero-based IDs; this class does
/// not create threads or determine how many threads participate.
template <typename Ty> class StaticLoopChunker {

  /// Generic loop nest that handles block and/or thread distribution in the
  /// absence of user specified chunk sizes. This implicitly picks a block chunk
  /// size equal to NumThreads and a thread chunk size equal to one. In contrast
  /// to the chunked version we can get away with a single loop in this case.
  ///
  /// \param[in] LoopBody Callback receiving a normalized iteration index and
  /// Arg.
  /// \param[in] Arg Opaque argument passed to LoopBody.
  /// \param[in] NumBlocks Number of participating blocks.
  /// \param[in] BId Zero-based block ID.
  /// \param[in] NumThreads Actual number of participating threads per block.
  /// \param[in] TId Zero-based participating thread ID within the block.
  /// \param[in] NumIters Number of iterations in the normalized range [0,
  /// NumIters).
  /// \param[in] OneIterationPerThread If true, each thread executes at most
  /// one loop iteration. This avoids an outer loop over iterations/chunks.
  static void normalizedLoopNestNoChunk(void (*LoopBody)(Ty, void *), void *Arg,
                                        Ty NumBlocks, Ty BId, Ty NumThreads,
                                        Ty TId, Ty NumIters,
                                        bool OneIterationPerThread) {
    Ty KernelIteration = NumBlocks * NumThreads;

    // Start index in the normalized space.
    Ty IV = BId * NumThreads + TId;
    ASSERT(IV >= 0, "Bad index");

    // Cover the entire iteration space, assumptions in the caller might allow
    // to simplify this loop to a conditional.
    if (IV < NumIters) {
      do {
        // Execute the loop body.
        LoopBody(IV, Arg);

        // Every thread executed one block and thread chunk now.
        IV += KernelIteration;

        if (OneIterationPerThread)
          return;
      } while (IV < NumIters);
    }
  }

  /// Generic loop nest that handles block and/or thread distribution in the
  /// presence of user specified chunk sizes (for at least one of them).
  ///
  /// \param[in] LoopBody Callback receiving a normalized iteration index and
  /// Arg.
  /// \param[in] Arg Opaque argument passed to LoopBody.
  /// \param[in] BlockChunk Number of iterations in a block chunk.
  /// \param[in] NumBlocks Number of participating blocks.
  /// \param[in] BId Zero-based block ID.
  /// \param[in] ThreadChunk Number of iterations in a thread chunk.
  /// \param[in] NumThreads Actual number of participating threads per block.
  /// \param[in] TId Zero-based participating thread ID within the block.
  /// \param[in] NumIters Number of iterations in the normalized range [0,
  /// NumIters).
  /// \param[in] OneIterationPerThread If true, each thread executes at most
  /// one loop iteration. This avoids an outer loop over iterations/chunks.
  /// Returns after the first call to LoopBody, even within a thread chunk.
  static void normalizedLoopNestChunked(void (*LoopBody)(Ty, void *), void *Arg,
                                        Ty BlockChunk, Ty NumBlocks, Ty BId,
                                        Ty ThreadChunk, Ty NumThreads, Ty TId,
                                        Ty NumIters,
                                        bool OneIterationPerThread) {
    Ty KernelIteration = NumBlocks * BlockChunk;
    Ty ThreadIteration = NumThreads * ThreadChunk;

    // Start index in the chunked space.
    Ty IV = BId * BlockChunk + TId * ThreadChunk;
    ASSERT(IV >= 0, "Bad index");

    // Cover the entire iteration space, assumptions in the caller might allow
    // to simplify this loop to a conditional.
    do {
      Ty ChunkStart = IV;

      Ty BlockChunkLeft =
          BlockChunk >= TId * ThreadChunk ? BlockChunk - TId * ThreadChunk : 0;
      while (BlockChunkLeft) {
        Ty ThreadChunkStart = IV;
        Ty ThreadChunkLeft =
            ThreadChunk <= BlockChunkLeft ? ThreadChunk : BlockChunkLeft;

        while (ThreadChunkLeft--) {
          // Given the blocking it's hard to keep track of what to execute.
          if (IV >= NumIters)
            return;

          // Execute the loop body.
          LoopBody(IV, Arg);

          if (OneIterationPerThread)
            return;

          ++IV;
        }

        // Take the next chunk assigned to this thread within the block chunk.
        if (ThreadIteration >= BlockChunkLeft)
          break;
        BlockChunkLeft -= ThreadIteration;
        IV = ThreadChunkStart + ThreadIteration;
      }

      // Advance from the chunk start, independent of progress within the chunk.
      IV = ChunkStart + KernelIteration;
    } while (IV < NumIters);
  }

public:
  /// Distribute loop iterations among the threads of one block.
  /// \param[in] LoopBody Callback receiving a normalized iteration index and
  /// Arg.
  /// \param[in] Arg Opaque argument passed to LoopBody.
  /// \param[in] NumIters Number of iterations in the normalized range [0,
  /// NumIters).
  /// \param[in] NumThreads Actual number of participating threads per block.
  /// \param[in] TId Zero-based participating thread ID within the block.
  /// \param[in] ThreadChunk Number of iterations in a thread chunk.
  /// \param[in] OneIterationPerThread If true, each thread executes at most
  /// one loop iteration. This avoids an outer loop over iterations/chunks.
  static void For(void (*LoopBody)(Ty, void *), void *Arg, Ty NumIters,
                  Ty NumThreads, Ty TId, Ty ThreadChunk,
                  bool OneIterationPerThread) {
    ASSERT(NumIters >= 0, "Bad iteration count");
    ASSERT(NumThreads > 0, "Bad thread count");
    ASSERT(TId >= 0 && TId < NumThreads, "Bad thread ID");
    ASSERT(ThreadChunk >= 0, "Bad thread count");

    // Treat the threads as a single block.
    Ty NumBlocks = 1;
    Ty BId = 0;

    // If the thread chunk is not specified we pick a default now.
    if (ThreadChunk == 0)
      ThreadChunk = 1;

    // If we know we have more threads than iterations we can indicate that to
    // avoid an outer loop.
    if (OneIterationPerThread)
      ASSERT(NumThreads >= NumIters, "Broken assumption");

    if (ThreadChunk != 1) {
      // Each block chunk contains one chunk per participating thread.
      Ty BlockChunk = NumThreads * ThreadChunk;
      normalizedLoopNestChunked(LoopBody, Arg, BlockChunk, NumBlocks, BId,
                                ThreadChunk, NumThreads, TId, NumIters,
                                OneIterationPerThread);
    } else
      normalizedLoopNestNoChunk(LoopBody, Arg, NumBlocks, BId, NumThreads, TId,
                                NumIters, OneIterationPerThread);
  }

  /// Distribute loop iterations among blocks, with one participant per block.
  /// \param[in] LoopBody Callback receiving a normalized iteration index and
  /// Arg.
  /// \param[in] Arg Opaque argument passed to LoopBody.
  /// \param[in] NumIters Number of iterations in the normalized range [0,
  /// NumIters).
  /// \param[in] NumBlocks Number of participating blocks.
  /// \param[in] BId Zero-based block ID.
  /// \param[in] BlockChunk Number of iterations in a block chunk.
  /// \param[in] OneIterationPerThread If true, each thread executes at most
  /// one loop iteration. This avoids an outer loop over iterations/chunks.
  static void Distribute(void (*LoopBody)(Ty, void *), void *Arg, Ty NumIters,
                         Ty NumBlocks, Ty BId, Ty BlockChunk,
                         bool OneIterationPerThread) {
    ASSERT(NumIters >= 0, "Bad iteration count");
    ASSERT(NumBlocks > 0, "Bad block count");
    ASSERT(BId >= 0 && BId < NumBlocks, "Bad block ID");
    ASSERT(BlockChunk >= 0, "Bad block count");

    // Each team executes with a single thread.
    Ty NumThreads = 1;
    Ty TId = 0;

    // If the block chunk is not specified we pick a default now.
    if (BlockChunk == 0)
      BlockChunk = NumThreads;

    // If we know we have more blocks than iterations we can indicate that to
    // avoid an outer loop.
    if (OneIterationPerThread)
      ASSERT(NumBlocks >= NumIters, "Broken assumption");

    if (BlockChunk != NumThreads) {
      // The single thread executes the entire block chunk.
      Ty ThreadChunk = BlockChunk;
      normalizedLoopNestChunked(LoopBody, Arg, BlockChunk, NumBlocks, BId,
                                ThreadChunk, NumThreads, TId, NumIters,
                                OneIterationPerThread);
    } else
      normalizedLoopNestNoChunk(LoopBody, Arg, NumBlocks, BId, NumThreads, TId,
                                NumIters, OneIterationPerThread);
  }

  /// Distribute loop iterations among blocks and their participating threads.
  /// \param[in] LoopBody Callback receiving a normalized iteration index and
  /// Arg.
  /// \param[in] Arg Opaque argument passed to LoopBody.
  /// \param[in] NumIters Number of iterations in the normalized range [0,
  /// NumIters).
  /// \param[in] NumThreads Actual number of participating threads per block.
  /// \param[in] TId Zero-based participating thread ID within the block.
  /// \param[in] NumBlocks Number of participating blocks.
  /// \param[in] BId Zero-based block ID.
  /// \param[in] TeamThreads Actual number of threads per block.
  /// \param[in] BlockChunk Number of iterations in a block chunk.
  /// \param[in] ThreadChunk Number of iterations in a thread chunk.
  /// \param[in] OneIterationPerThread If true, each thread executes at most
  /// one loop iteration. This avoids an outer loop over iterations/chunks.
  static void DistributeFor(void (*LoopBody)(Ty, void *), void *Arg,
                            Ty NumIters, Ty NumThreads, Ty TId, Ty NumBlocks,
                            Ty BId, Ty TeamThreads, Ty BlockChunk,
                            Ty ThreadChunk, bool OneIterationPerThread) {
    ASSERT(NumIters >= 0, "Bad iteration count");
    ASSERT(NumBlocks > 0, "Bad block count");
    ASSERT(BId >= 0 && BId < NumBlocks, "Bad block ID");
    ASSERT(BlockChunk >= 0, "Bad block count");
    ASSERT(ThreadChunk >= 0, "Bad thread count");

    // The index is BId * NumThreads + TId, so NumThreads must be the real
    // block size; a larger value strides past each block and drops iterations.
    if (OneIterationPerThread)
      NumThreads = TeamThreads;

    ASSERT(NumThreads > 0, "Bad thread count");
    ASSERT(TId >= 0 && TId < NumThreads, "Bad thread ID");

    // If the block chunk is not specified we pick a default now.
    if (BlockChunk == 0)
      BlockChunk = NumThreads;

    // If the thread chunk is not specified we pick a default now.
    if (ThreadChunk == 0)
      ThreadChunk = 1;

    // If we know we have more threads (across all blocks) than iterations we
    // can indicate that to avoid an outer loop.
    if (OneIterationPerThread)
      ASSERT(NumBlocks * NumThreads >= NumIters, "Broken assumption");

    if (BlockChunk != NumThreads || ThreadChunk != 1)
      normalizedLoopNestChunked(LoopBody, Arg, BlockChunk, NumBlocks, BId,
                                ThreadChunk, NumThreads, TId, NumIters,
                                OneIterationPerThread);
    else
      normalizedLoopNestNoChunk(LoopBody, Arg, NumBlocks, BId, NumThreads, TId,
                                NumIters, OneIterationPerThread);
  }
};

} // namespace ompx

#endif // OMPTARGET_STATIC_LOOP_CHUNKER_H
