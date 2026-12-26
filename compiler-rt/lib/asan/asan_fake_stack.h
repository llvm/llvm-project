//===-- asan_fake_stack.h ---------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is a part of AddressSanitizer, an address sanity checker.
//
// ASan-private header for asan_fake_stack.cpp, implements FakeStack.
//===----------------------------------------------------------------------===//

#ifndef ASAN_FAKE_STACK_H
#define ASAN_FAKE_STACK_H

#include "sanitizer_common/sanitizer_atomic.h"
#include "sanitizer_common/sanitizer_common.h"

namespace __asan {

// Fake stack frame contains local variables of one function.
struct FakeFrame {
  uptr magic;  // Modified by the instrumented code.
  uptr descr;  // Modified by the instrumented code.
  uptr pc;     // Modified by the instrumented code.
  uptr real_stack;
};

// For each thread we create a fake stack and place stack objects on this fake
// stack instead of the real stack. The fake stack is not really a stack but
// a fast malloc-like allocator so that when a function exits the fake stack
// is not popped but remains there for quite some time until gets used again.
// So, we poison the objects on the fake stack when function returns.
// It helps us find use-after-return bugs.
// Each size class (11 powers of two from 64 bytes to 64 KiB) holds a
// prepend-only singly-linked list of mmap-ed blocks allocated lazily on first
// use. Allocation scans the head block's flags array round-robin; if live
// occupancy reaches 50% when the cursor wraps around, a new block of double
// the capacity is prepended. Previous blocks remain mapped for live frames,
// GC, and UAR reports until Destroy().
class FakeStack {
  static const uptr kMinStackFrameSizeLog = 6;   // Min frame is 64B.
  static const uptr kMaxStackFrameSizeLog = 16;  // Max stack frame is 64K.
  static const uptr kInitialClassSizeLog = 16;   // Start at 64K per class.
  static const uptr kMinFramesPerBlock = 4;
  static_assert(kMaxStackFrameSizeLog >= kMinStackFrameSizeLog);

  struct Block {
    Block* next;
    uptr mapped_size;
    uptr num_frames;     // Power of 2, >= kMinFramesPerBlock.
    uptr hint_position;  // Monotonic allocation cursor.
    u8* frames;          // Aligned to BytesInSizeClass(class_id).

    u8* flags() {
      return reinterpret_cast<u8*>(this) +
             RoundUpTo(sizeof(Block), sizeof(u64));
    }
    const u8* flags() const {
      return reinterpret_cast<const u8*>(this) +
             RoundUpTo(sizeof(Block), sizeof(u64));
    }

    static Block* Create(uptr class_id, uptr num_frames, Block* next);
    void Destroy(uptr class_id);
  };

 public:
  static const uptr kNumberOfSizeClasses =
      kMaxStackFrameSizeLog - kMinStackFrameSizeLog + 1;

  static FakeStack* Create();

  void Destroy(int tid);

  static uptr InitialNumFrames(uptr class_id) {
    uptr frame_size_log = kMinStackFrameSizeLog + class_id;
    if (frame_size_log >= kInitialClassSizeLog)
      return kMinFramesPerBlock;
    uptr n = static_cast<uptr>(1) << (kInitialClassSizeLog - frame_size_log);
    return n < kMinFramesPerBlock ? kMinFramesPerBlock : n;
  }

  // Allocate a fake frame; grows the class's block list instead of returning 0.
  FakeFrame* Allocate(uptr class_id, uptr real_stack);

  // Deallocate the fake frame: read the saved flag address and write 0 there.
  static void Deallocate(uptr x, uptr class_id) {
    **SavedFlagPtr(x, class_id) = 0;
  }

  // Poison the entire FakeStack's shadow with the magic value.
  void PoisonAll(u8 magic);

  // Return the beginning of the FakeFrame or 0 if the address is not ours.
  uptr AddrIsInFakeStack(uptr addr, uptr *frame_beg, uptr *frame_end);
  USED uptr AddrIsInFakeStack(uptr addr) {
    uptr t1, t2;
    return AddrIsInFakeStack(addr, &t1, &t2);
  }

  // Number of bytes in a fake frame of this size class.
  static uptr BytesInSizeClass(uptr class_id) {
    return static_cast<uptr>(1) << (class_id + kMinStackFrameSizeLog);
  }

  // The fake frame is guaranteed to have a right redzone.
  // We use the last word of that redzone to store the address of the flag
  // that corresponds to the current frame to make faster deallocation.
  static u8 **SavedFlagPtr(uptr x, uptr class_id) {
    return reinterpret_cast<u8 **>(x + BytesInSizeClass(class_id) - sizeof(x));
  }

  void HandleNoReturn();
  void GC(uptr real_stack);

  void ForEachFakeFrame(RangeIteratorCallback callback, void *arg);

 private:
  FakeStack() {}
  Block* GetCurrentBlock(uptr class_id) {
    return reinterpret_cast<Block*>(
        atomic_load(&blocks_[class_id], memory_order_acquire));
  }
  Block* Grow(uptr class_id, Block* expected);
  template <typename Fn>
  void ForEachAllocatedFrame(Fn fn);

  // Must match the number of uses of DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID.
  COMPILER_CHECK(kNumberOfSizeClasses == 11);

  atomic_uintptr_t blocks_[kNumberOfSizeClasses];
  bool needs_gc_;
};

void ResetTLSFakeStack();

}  // namespace __asan

#endif  // ASAN_FAKE_STACK_H
