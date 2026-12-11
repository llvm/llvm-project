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

struct IdentTy;

namespace ompx {

/// Static loop scheduling with queries supplied by Runtime.
/// The adapter provides thread and block IDs, team dimensions, and access to
/// the execution state.
template <typename Ty, typename Runtime> class StaticLoopChunker {

  /// Generic loop nest that handles block and/or thread distribution in the
  /// absence of user specified chunk sizes. This implicitly picks a block chunk
  /// size equal to the number of threads in the block and a thread chunk size
  /// equal to one. In contrast to the chunked version we can get away with a
  /// single loop in this case
  static void NormalizedLoopNestNoChunk(void (*LoopBody)(Ty, void *), void *Arg,
                                        Ty NumBlocks, Ty BId, Ty NumThreads,
                                        Ty TId, Ty NumIters,
                                        uint8_t OneIterationPerThread) {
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
  static void NormalizedLoopNestChunked(void (*LoopBody)(Ty, void *), void *Arg,
                                        Ty BlockChunk, Ty NumBlocks, Ty BId,
                                        Ty ThreadChunk, Ty NumThreads, Ty TId,
                                        Ty NumIters,
                                        uint8_t OneIterationPerThread) {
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
  /// Worksharing `for`-loop.
  /// \param[in] Loc Description of source location
  /// \param[in] LoopBody Function which corresponds to loop body
  /// \param[in] Arg Pointer to struct which contains loop body args
  /// \param[in] NumIters Number of loop iterations
  /// \param[in] NumThreads Number of GPU threads
  /// \param[in] ThreadChunk Size of thread chunk
  /// \param[in] OneIterationPerThread If true/nonzero, each thread executes
  /// only one loop iteration or one thread chunk. This avoids an outer loop
  /// over all loop iterations/chunks.
  static void For(IdentTy *Loc, void (*LoopBody)(Ty, void *), void *Arg,
                  Ty NumIters, Ty NumThreads, Ty ThreadChunk,
                  uint8_t OneIterationPerThread) {
    ASSERT(NumIters >= 0, "Bad iteration count");
    ASSERT(ThreadChunk >= 0, "Bad thread count");

    // All threads need to participate but we don't know if we are in a
    // parallel at all or if the user might have used a `num_threads` clause
    // on the parallel and reduced the number compared to the block size.
    // Since nested parallels are possible too we need to get the thread id
    // from the `omp` getter and not the mapping directly.
    Ty TId = Runtime::getThreadNum();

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
      NormalizedLoopNestChunked(LoopBody, Arg, BlockChunk, NumBlocks, BId,
                                ThreadChunk, NumThreads, TId, NumIters,
                                OneIterationPerThread);
    } else
      NormalizedLoopNestNoChunk(LoopBody, Arg, NumBlocks, BId, NumThreads, TId,
                                NumIters, OneIterationPerThread);
  }

  /// Worksharing `distribute`-loop.
  /// \param[in] Loc Description of source location
  /// \param[in] LoopBody Function which corresponds to loop body
  /// \param[in] Arg Pointer to struct which contains loop body args
  /// \param[in] NumIters Number of loop iterations
  /// \param[in] BlockChunk Size of block chunk
  /// \param[in] OneIterationPerThread If true/nonzero, each thread executes
  /// only one loop iteration or one thread chunk. This avoids an outer loop
  /// over all loop iterations/chunks.
  static void Distribute(IdentTy *Loc, void (*LoopBody)(Ty, void *), void *Arg,
                         Ty NumIters, Ty BlockChunk,
                         uint8_t OneIterationPerThread) {
    ASSERT(Runtime::getLevel() == 0, "Bad distribute");
    ASSERT(Runtime::getActiveLevel() == 0, "Bad distribute");
    ASSERT(Runtime::getParallelRegionFn() == nullptr, "Bad distribute");
    ASSERT(Runtime::getParallelTeamSize() == 1, "Bad distribute");

    ASSERT(NumIters >= 0, "Bad iteration count");
    ASSERT(BlockChunk >= 0, "Bad block count");

    // Each team executes with a single thread.
    Ty NumThreads = 1;
    Ty TId = 0;

    // All teams need to participate.
    Ty NumBlocks = Runtime::getNumberOfBlocksInKernel();
    Ty BId = Runtime::getBlockIdInKernel();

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
      NormalizedLoopNestChunked(LoopBody, Arg, BlockChunk, NumBlocks, BId,
                                ThreadChunk, NumThreads, TId, NumIters,
                                OneIterationPerThread);
    } else
      NormalizedLoopNestNoChunk(LoopBody, Arg, NumBlocks, BId, NumThreads, TId,
                                NumIters, OneIterationPerThread);

    ASSERT(Runtime::getLevel() == 0, "Bad distribute");
    ASSERT(Runtime::getActiveLevel() == 0, "Bad distribute");
    ASSERT(Runtime::getParallelRegionFn() == nullptr, "Bad distribute");
    ASSERT(Runtime::getParallelTeamSize() == 1, "Bad distribute");
  }

  /// Worksharing `distribute parallel for`-loop.
  /// \param[in] Loc Description of source location
  /// \param[in] LoopBody Function which corresponds to loop body
  /// \param[in] Arg Pointer to struct which contains loop body args
  /// \param[in] NumIters Number of loop iterations
  /// \param[in] NumThreads Number of GPU threads
  /// \param[in] BlockChunk Size of block chunk
  /// \param[in] ThreadChunk Size of thread chunk
  /// \param[in] OneIterationPerThread If true/nonzero, each thread executes
  /// only one loop iteration or one thread chunk. This avoids an outer loop
  /// over all loop iterations/chunks.
  static void DistributeFor(IdentTy *Loc, void (*LoopBody)(Ty, void *),
                            void *Arg, Ty NumIters, Ty NumThreads,
                            Ty BlockChunk, Ty ThreadChunk,
                            uint8_t OneIterationPerThread) {
    ASSERT(Runtime::getLevel() == 1, "Bad distribute");
    ASSERT(Runtime::getActiveLevel() == 1, "Bad distribute");
    ASSERT(Runtime::getParallelRegionFn() == nullptr, "Bad distribute");

    ASSERT(NumIters >= 0, "Bad iteration count");
    ASSERT(BlockChunk >= 0, "Bad block count");
    ASSERT(ThreadChunk >= 0, "Bad thread count");

    // All threads need to participate but the user might have used a
    // `num_threads` clause on the parallel and reduced the number compared to
    // the block size.
    Ty TId = Runtime::getThreadIdInBlock();

    // All teams need to participate.
    Ty NumBlocks = Runtime::getNumberOfBlocksInKernel();
    Ty BId = Runtime::getBlockIdInKernel();

    // The index is BId * NumThreads + TId, so NumThreads must be the real
    // block size; a larger value strides past each block and drops iterations.
    if (OneIterationPerThread)
      NumThreads = static_cast<Ty>(Runtime::getMaxTeamThreads());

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
      NormalizedLoopNestChunked(LoopBody, Arg, BlockChunk, NumBlocks, BId,
                                ThreadChunk, NumThreads, TId, NumIters,
                                OneIterationPerThread);
    else
      NormalizedLoopNestNoChunk(LoopBody, Arg, NumBlocks, BId, NumThreads, TId,
                                NumIters, OneIterationPerThread);

    ASSERT(Runtime::getLevel() == 1, "Bad distribute");
    ASSERT(Runtime::getActiveLevel() == 1, "Bad distribute");
    ASSERT(Runtime::getParallelRegionFn() == nullptr, "Bad distribute");
  }
};

} // namespace ompx

#endif // OMPTARGET_STATIC_LOOP_CHUNKER_H
