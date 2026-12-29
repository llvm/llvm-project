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

#ifndef ASSERT
#error "Define ASSERT(Condition, Message) before including this header"
#endif

namespace ompx {

/// Static loop scheduling with explicit thread and block IDs and dimensions.
/// A block is a scheduling group of threads. The caller supplies the number of
/// participating blocks and threads and their zero-based IDs; this class does
/// not create threads or determine how many threads participate.
template <typename Ty> class StaticLoopChunker {

  static Ty min(Ty A, Ty B) { return A < B ? A : B; }

  // Return the product of nonnegative factors, or End on overflow.
  // An overflowing product lies beyond any representable iteration range.
  static Ty productOrEnd(Ty A, Ty B, Ty End) {
    ASSERT(A >= 0, "Negative product factor");
    ASSERT(B >= 0, "Negative product factor");
    Ty Product;
    return __builtin_mul_overflow(A, B, &Product) ? End : Product;
  }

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
    // Check the block start and thread offset before adding them, since
    // their sum can overflow even when the block start is representable.
    const Ty BlockStart = productOrEnd(BId, NumThreads, NumIters);
    if (BlockStart >= NumIters || TId >= NumIters - BlockStart)
      return;

    // Distance between successive iterations assigned to the same thread.
    const Ty KernelIteration = productOrEnd(NumBlocks, NumThreads, NumIters);
    // Cover this thread's iterations. Clamp the final advance to the exclusive
    // end so adding the stride cannot overflow.
    for (Ty IV = BlockStart + TId; IV < NumIters;
         IV += min(KernelIteration, NumIters - IV)) {
      LoopBody(IV, Arg);
      if (OneIterationPerThread)
        return;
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
    // Check the block start and thread offset separately before adding them;
    // their sum can overflow even when each product is representable.
    const Ty BlockStart = productOrEnd(BId, BlockChunk, NumIters);
    if (BlockStart >= NumIters)
      return;
    const Ty ThreadOffset = productOrEnd(TId, ThreadChunk, BlockChunk);
    if (ThreadOffset >= BlockChunk)
      return;
    // An offset within the block chunk may exceed a partial final block.
    if (ThreadOffset >= NumIters - BlockStart)
      return;

    // Distances to this block's next block chunk and this thread's next
    // thread chunk within a block chunk.
    const Ty KernelIteration = productOrEnd(NumBlocks, BlockChunk, NumIters);
    const Ty ThreadIteration =
        productOrEnd(NumThreads, ThreadChunk, BlockChunk);

    // Visit this block's chunks, retaining this thread's initial offset.
    // Chunk starts advance independently of IV's progress. Clamp each stride
    // to the remaining range so the final step reaches the exclusive end
    // without overflowing.
    for (Ty ChunkStart = BlockStart + ThreadOffset; ChunkStart < NumIters;
         ChunkStart += min(KernelIteration, NumIters - ChunkStart)) {
      // ChunkStart includes ThreadOffset. The remaining block span excludes
      // that offset and is clipped to the overall iteration range.
      const Ty BlockEnd =
          ChunkStart + min(BlockChunk - ThreadOffset, NumIters - ChunkStart);

      // Visit this thread's chunks within the current block chunk.
      for (Ty ThreadChunkStart = ChunkStart; ThreadChunkStart < BlockEnd;
           ThreadChunkStart +=
           min(ThreadIteration, BlockEnd - ThreadChunkStart)) {
        const Ty ChunkLength = min(ThreadChunk, BlockEnd - ThreadChunkStart);
        const Ty ThreadChunkEnd = ThreadChunkStart + ChunkLength;
        for (Ty IV = ThreadChunkStart; IV < ThreadChunkEnd; ++IV) {
          LoopBody(IV, Arg);
          if (OneIterationPerThread)
            return;
        }
      }
    }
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
      Ty BlockChunk = productOrEnd(NumThreads, ThreadChunk, NumIters);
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
      ASSERT(productOrEnd(NumBlocks, NumThreads, NumIters) >= NumIters,
             "Broken assumption");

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
