//===-- asan_fake_stack.cpp -----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is a part of AddressSanitizer, an address sanity checker.
//
// FakeStack is used to detect use-after-return bugs.
//===----------------------------------------------------------------------===//

#include "asan_allocator.h"
#include "asan_poisoning.h"
#include "asan_thread.h"
#include "sanitizer_common/sanitizer_mem_inline.h"

namespace __asan {

namespace {
struct ShadowPattern {
  u8 data[256];
  constexpr ShadowPattern() : data{} {
    for (uptr i = 128; i < 256; i++) data[i] = kAsanStackRightRedzoneMagic;
  }
};
alignas(64) constexpr ShadowPattern kShadowPattern;
}  // namespace

static const u64 kAllocaRedzoneSize = 32UL;
static const u64 kAllocaRedzoneMask = 31UL;

NOINLINE static void SetShadowSlow(uptr ptr, uptr size, uptr class_id,
                                   u8 magic) {
  PoisonShadow(ptr, size, magic);
  if (magic == 0) {
    uptr redzone_size = FakeStack::BytesInSizeClass(class_id) - size;
    PoisonShadow(ptr + size, redzone_size, kAsanStackRightRedzoneMagic);
  }
}

// For small size classes inline PoisonShadow for better performance.
template <uptr ClassId>
static ALWAYS_INLINE void SetShadow(uptr ptr, uptr size, u8 magic) {
  DCHECK(AddrIsAlignedByGranularity(ptr + size));
  if constexpr (ASAN_SHADOW_SCALE != 3 || ClassId > 6) {
    // The size class is too big, it's cheaper to poison only size bytes.
    SetShadowSlow(ptr, size, ClassId, magic);
    return;
  }
  // This code expects ASAN_SHADOW_SCALE=3.
  constexpr uptr kNumBytes = ((uptr)8) << ClassId;
  const uptr kClassSize = FakeStack::BytesInSizeClass(ClassId);
  DCHECK(AddrIsInMem(ptr));
  u64* shadow = reinterpret_cast<u64*>(MEM_TO_SHADOW(ptr));
  if constexpr (ClassId <= 4) {
    if (magic == 0) {
      DCHECK_LE(size, kClassSize);
      const u8* src = kShadowPattern.data + 128 - (size >> ASAN_SHADOW_SCALE);
      CopyBytesInline<kNumBytes>(shadow, src);
      return;
    }
  }

  FillBytesInline<kNumBytes>(shadow, magic);
  if constexpr (ClassId > 4) {
    if (magic == 0) {
      uptr redzone_size = kClassSize - size;
      PoisonShadow(ptr + size, redzone_size, kAsanStackRightRedzoneMagic);
    }
  }
}

static void SetShadow(uptr ptr, uptr size, uptr class_id, u8 magic) {
  switch (class_id) {
    case 0:
      SetShadow<0>(ptr, size, magic);
      return;
    case 1:
      SetShadow<1>(ptr, size, magic);
      return;
    case 2:
      SetShadow<2>(ptr, size, magic);
      return;
    case 3:
      SetShadow<3>(ptr, size, magic);
      return;
    case 4:
      SetShadow<4>(ptr, size, magic);
      return;
    case 5:
      SetShadow<5>(ptr, size, magic);
      return;
    case 6:
      SetShadow<6>(ptr, size, magic);
      return;
    default:
      SetShadowSlow(ptr, size, class_id, magic);
      return;
  }
}

static NOINLINE bool ShouldGrow(const u8* flags, uptr num_frames) {
  uptr live = 0;
  uptr i = 0;
  for (; i + sizeof(u64) <= num_frames; i += sizeof(u64)) {
    u64 word = *reinterpret_cast<const u64*>(flags + i);
    if (!word)
      continue;
    DCHECK_EQ(word & ~0x0101010101010101ULL, 0ULL);
    live += (word * 0x0101010101010101ULL) >> 56;
  }
  for (; i < num_frames; i++) live += flags[i];
  return live * 2 >= num_frames;
}

FakeStack::Block* FakeStack::Block::Create(uptr class_id, uptr num_frames,
                                           Block* next) {
  const uptr frame_size = BytesInSizeClass(class_id);
  const uptr page_size = GetPageSizeCached();
  const uptr header_and_flags =
      RoundUpTo(sizeof(Block), sizeof(u64)) + num_frames;
  const uptr max_frames_offset =
      frame_size > page_size
          ? RoundUpTo(header_and_flags, page_size) + (frame_size - page_size)
          : RoundUpTo(header_and_flags, frame_size);
  const uptr data_size = num_frames * frame_size;
  const uptr mapped_size = RoundUpTo(max_frames_offset + data_size, page_size);
  void* mem = __asan::flags()->uar_noreserve
                  ? MmapNoReserveOrDie(mapped_size, "FakeStack")
                  : MmapOrDie(mapped_size, "FakeStack");
  Block* b = reinterpret_cast<Block*>(mem);
  b->next = next;
  b->mapped_size = mapped_size;
  b->num_frames = num_frames;
  b->hint_position = 0;
  b->frames = reinterpret_cast<u8*>(
      RoundUpTo(reinterpret_cast<uptr>(mem) + header_and_flags, frame_size));
  DCHECK_LE(b->frames + data_size, reinterpret_cast<u8*>(mem) + mapped_size);
  return b;
}

void FakeStack::Block::Destroy(uptr class_id) {
  PoisonShadow(reinterpret_cast<uptr>(frames),
               num_frames * BytesInSizeClass(class_id), 0);
  uptr size = mapped_size;
  FlushUnneededASanShadowMemory(reinterpret_cast<uptr>(this), size);
  UnmapOrDie(this, size);
}

FakeStack* FakeStack::Create() {
  uptr size = RoundUpTo(sizeof(FakeStack), GetPageSizeCached());
  FakeStack* res = reinterpret_cast<FakeStack*>(
      flags()->uar_noreserve ? MmapNoReserveOrDie(size, "FakeStack")
                             : MmapOrDie(size, "FakeStack"));
  VReport(1, "T%d: FakeStack created: %p, noreserve=%d\n",
          GetCurrentTidOrInvalid(), (void*)res, flags()->uar_noreserve);
  return res;
}

NOINLINE FakeStack::Block* FakeStack::Grow(uptr class_id, Block* expected) {
  const uptr frame_size_log = kMinStackFrameSizeLog + class_id;
  uptr num_frames = InitialNumFrames(class_id);
  if (expected) {
    CHECK_LT(expected->num_frames,
             static_cast<uptr>(1) << (SANITIZER_WORDSIZE - 2 - frame_size_log));
    num_frames = expected->num_frames * 2;
  }
  Block* new_block = Block::Create(class_id, num_frames, expected);
  uptr expected_raw = reinterpret_cast<uptr>(expected);
  if (atomic_compare_exchange_strong(&blocks_[class_id], &expected_raw,
                                     reinterpret_cast<uptr>(new_block),
                                     memory_order_acq_rel)) {
    return new_block;
  }
  new_block->Destroy(class_id);
  return reinterpret_cast<Block*>(expected_raw);
}

void FakeStack::Destroy(int tid) {
  if (Verbosity() >= 2) {
    InternalScopedString str;
    for (uptr class_id = 0; class_id < kNumberOfSizeClasses; class_id++) {
      Block* b = GetCurrentBlock(class_id);
      uptr num_blocks = 0;
      for (Block* it = b; it; it = it->next) num_blocks++;
      str.AppendF("%zd: %zd/%zd (%zd blocks); ", class_id,
                  b ? b->hint_position : 0, b ? b->num_frames : 0, num_blocks);
    }
    Report("T%d: FakeStack destroyed: %s\n", tid, str.data());
  }
  for (uptr class_id = 0; class_id < kNumberOfSizeClasses; class_id++) {
    Block* b = GetCurrentBlock(class_id);
    atomic_store(&blocks_[class_id], 0, memory_order_relaxed);
    while (b) {
      Block* next = b->next;
      b->Destroy(class_id);
      b = next;
    }
  }
  UnmapOrDie(this, RoundUpTo(sizeof(FakeStack), GetPageSizeCached()));
}

void FakeStack::PoisonAll(u8 magic) {
  for (uptr class_id = 0; class_id < kNumberOfSizeClasses; class_id++) {
    const uptr frame_size = BytesInSizeClass(class_id);
    for (Block* b = GetCurrentBlock(class_id); b; b = b->next)
      PoisonShadow(reinterpret_cast<uptr>(b->frames),
                   b->num_frames * frame_size, magic);
  }
}

#if !defined(_MSC_VER) || defined(__clang__)
ALWAYS_INLINE USED
#endif
    FakeFrame* FakeStack::Allocate(uptr class_id, uptr real_stack) {
  CHECK_LT(class_id, kNumberOfSizeClasses);
  if (UNLIKELY(needs_gc_))
    GC(real_stack);
  Block* block = GetCurrentBlock(class_id);
  if (UNLIKELY(!block))
    block = Grow(class_id, nullptr);
  for (;;) {
    const uptr num_frames = block->num_frames;
    const uptr mask = num_frames - 1;
    u8* flags = block->flags();
    for (uptr i = 0; i < num_frames; i++) {
      uptr h = block->hint_position++;
      uptr pos = h & mask;
      if (UNLIKELY(pos == 0 && h != 0) && ShouldGrow(flags, num_frames))
        break;
      // Checking and setting flags[pos] is intentionally non-atomic: a signal
      // handler increments hint_position and inspects a different slot.
      if (flags[pos])
        continue;
      flags[pos] = 1;
      FakeFrame* res = reinterpret_cast<FakeFrame*>(
          block->frames + (pos << (kMinStackFrameSizeLog + class_id)));
      res->real_stack = real_stack;
      *SavedFlagPtr(reinterpret_cast<uptr>(res), class_id) = &flags[pos];
      return res;
    }
    block = Grow(class_id, block);
  }
}

uptr FakeStack::AddrIsInFakeStack(uptr ptr, uptr* frame_beg, uptr* frame_end) {
  for (uptr class_id = 0; class_id < kNumberOfSizeClasses; class_id++) {
    const uptr frame_size_log = kMinStackFrameSizeLog + class_id;
    const uptr frame_size = static_cast<uptr>(1) << frame_size_log;
    for (Block* b = GetCurrentBlock(class_id); b; b = b->next) {
      uptr beg = reinterpret_cast<uptr>(b->frames);
      uptr size = b->num_frames << frame_size_log;
      if (ptr < beg || ptr >= beg + size)
        continue;
      uptr pos = (ptr - beg) >> frame_size_log;
      uptr res = beg + (pos << frame_size_log);
      *frame_end = res + frame_size;
      *frame_beg = res + sizeof(FakeFrame);
      return res;
    }
  }
  return 0;
}

void FakeStack::HandleNoReturn() { needs_gc_ = true; }

// Calls fn(frame, class_id, flag) for every frame whose allocation flag is set.
template <typename Fn>
ALWAYS_INLINE void FakeStack::ForEachAllocatedFrame(Fn fn) {
  for (uptr class_id = 0; class_id < kNumberOfSizeClasses; class_id++) {
    const uptr frame_size = BytesInSizeClass(class_id);
    for (Block* b = GetCurrentBlock(class_id); b; b = b->next) {
      u8* flags = b->flags();
      const uptr n = b->num_frames;
      for (uptr i = 0; i < n; i++) {
        // Most flags are usually clear: skip 8 at once.
        if (i + sizeof(u64) <= n && IsAligned((uptr)&flags[i], sizeof(u64)) &&
            *reinterpret_cast<u64*>(&flags[i]) == 0) {
          i += sizeof(u64) - 1;
          continue;
        }
        if (!flags[i])
          continue;
        u8* frame = b->frames + i * frame_size;
        fn(reinterpret_cast<FakeFrame*>(frame), class_id, &flags[i]);
      }
    }
  }
}

// Hack: The statement below is not true if we take into account sigaltstack or
// makecontext. It should be possible to make GC to discard wrong stack frame if
// we use these tools. For now, let's support the simplest case and allow GC to
// discard only frames from the default stack, assuming there is no buffer on
// the stack which is used for makecontext or sigaltstack.
//
// When throw, longjmp or some such happens we don't call OnFree() and
// as the result may leak one or more fake frames, but the good news is that
// we are notified about all such events by HandleNoReturn().
// If we recently had such no-return event we need to collect garbage frames.
// We do it based on their 'real_stack' values -- everything that is lower
// than the current real_stack is garbage.
NOINLINE void FakeStack::GC(uptr real_stack) {
  AsanThread* curr_thread = GetCurrentThread();
  if (!curr_thread)
    return;  // Try again when we have a thread.
  auto top = curr_thread->stack_top();
  auto bottom = curr_thread->stack_bottom();
  if (real_stack < bottom || real_stack > top)
    return;  // Not the default stack.

  ForEachAllocatedFrame([&](FakeFrame* ff, uptr class_id, u8* flag) {
    // GC only on the default stack.
    if (bottom < ff->real_stack && ff->real_stack < real_stack) {
      *flag = 0;
      // Poison the frame, so any access will be reported as UAR.
      SetShadow(reinterpret_cast<uptr>(ff), BytesInSizeClass(class_id),
                class_id, kAsanStackAfterReturnMagic);
    }
  });
  needs_gc_ = false;
}

void FakeStack::ForEachFakeFrame(RangeIteratorCallback callback, void* arg) {
  ForEachAllocatedFrame([&](FakeFrame* ff, uptr class_id, u8*) {
    uptr begin = reinterpret_cast<uptr>(ff);
    callback(begin, begin + BytesInSizeClass(class_id), arg);
  });
}

#if (SANITIZER_LINUX && !SANITIZER_ANDROID) || SANITIZER_FUCHSIA
static THREADLOCAL FakeStack* fake_stack_tls;

static FakeStack* GetTLSFakeStack() { return fake_stack_tls; }
static void SetTLSFakeStack(FakeStack* fs) { fake_stack_tls = fs; }
void ResetTLSFakeStack() { fake_stack_tls = nullptr; }
#else
static FakeStack* GetTLSFakeStack() { return nullptr; }
static void SetTLSFakeStack(FakeStack*) {}
void ResetTLSFakeStack() {}
#endif  // (SANITIZER_LINUX && !SANITIZER_ANDROID) || SANITIZER_FUCHSIA

static void SuppressFakeStack() {
  AsanThread* t = GetCurrentThread();
  if (t) {
    t->SuppressFakeStack();
  }
}

static void UnsuppressFakeStack() {
  AsanThread* t = GetCurrentThread();
  if (t) {
    t->UnsuppressFakeStack();
  }
}

static FakeStack* GetFakeStack() {
  AsanThread* t = GetCurrentThread();
  if (!t || t->IsFakeStackSuppressed())
    return nullptr;
  return t->get_or_create_fake_stack();
}

static FakeStack* GetFakeStackFast() {
  FakeStack* fs = GetTLSFakeStack();
  if (LIKELY(fs))
    return fs;
  if (!__asan_option_detect_stack_use_after_return)
    return nullptr;
  fs = GetFakeStack();
  if (LIKELY(fs))
    SetTLSFakeStack(fs);
  return fs;
}

static FakeStack* GetFakeStackFastAlways() {
  FakeStack* fs = GetTLSFakeStack();
  if (LIKELY(fs))
    return fs;
  fs = GetFakeStack();
  if (LIKELY(fs))
    SetTLSFakeStack(fs);
  return fs;
}

template <uptr ClassId>
static ALWAYS_INLINE uptr OnMalloc(uptr size) {
  FakeStack* fs = GetFakeStackFast();
  if (UNLIKELY(!fs))
    return 0;
  FakeFrame* ff = fs->Allocate(ClassId, GET_CURRENT_FRAME());
  uptr ptr = reinterpret_cast<uptr>(ff);
  SetShadow<ClassId>(ptr, size, 0);
  return ptr;
}

template <uptr ClassId>
static ALWAYS_INLINE uptr OnMallocAlways(uptr size) {
  FakeStack* fs = GetFakeStackFastAlways();
  if (UNLIKELY(!fs))
    return 0;
  FakeFrame* ff = fs->Allocate(ClassId, GET_CURRENT_FRAME());
  uptr ptr = reinterpret_cast<uptr>(ff);
  SetShadow<ClassId>(ptr, size, 0);
  return ptr;
}

template <uptr ClassId>
static ALWAYS_INLINE void OnFree(uptr ptr, uptr size) {
  FakeStack::Deallocate(ptr, ClassId);
  SetShadow<ClassId>(ptr, size, kAsanStackAfterReturnMagic);
}

}  // namespace __asan

// ---------------------- Interface ---------------- {{{1
using namespace __asan;
#define DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(class_id)                      \
  extern "C" SANITIZER_INTERFACE_ATTRIBUTE uptr                               \
  __asan_stack_malloc_##class_id(uptr size) {                                 \
    return OnMalloc<class_id>(size);                                          \
  }                                                                           \
  extern "C" SANITIZER_INTERFACE_ATTRIBUTE uptr                               \
  __asan_stack_malloc_always_##class_id(uptr size) {                          \
    return OnMallocAlways<class_id>(size);                                    \
  }                                                                           \
  extern "C" SANITIZER_INTERFACE_ATTRIBUTE void __asan_stack_free_##class_id( \
      uptr ptr, uptr size) {                                                  \
    OnFree<class_id>(ptr, size);                                              \
  }

DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(0)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(1)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(2)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(3)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(4)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(5)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(6)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(7)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(8)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(9)
DEFINE_STACK_MALLOC_FREE_WITH_CLASS_ID(10)

extern "C" {
// TODO: remove this method and fix tests that use it by setting
// -asan-use-after-return=never, after modal UAR flag lands
// (https://github.com/google/sanitizers/issues/1394)
SANITIZER_INTERFACE_ATTRIBUTE
void* __asan_get_current_fake_stack() { return GetFakeStackFast(); }

SANITIZER_INTERFACE_ATTRIBUTE
void* __asan_addr_is_in_fake_stack(void* fake_stack, void* addr, void** beg,
                                   void** end) {
  FakeStack* fs = reinterpret_cast<FakeStack*>(fake_stack);
  if (!fs)
    return nullptr;
  uptr frame_beg, frame_end;
  FakeFrame* frame = reinterpret_cast<FakeFrame*>(fs->AddrIsInFakeStack(
      reinterpret_cast<uptr>(addr), &frame_beg, &frame_end));
  if (!frame)
    return nullptr;
  if (frame->magic != kCurrentStackFrameMagic)
    return nullptr;
  if (beg)
    *beg = reinterpret_cast<void*>(frame_beg);
  if (end)
    *end = reinterpret_cast<void*>(frame_end);
  return reinterpret_cast<void*>(frame->real_stack);
}

SANITIZER_INTERFACE_ATTRIBUTE
void __asan_alloca_poison(uptr addr, uptr size) {
  uptr LeftRedzoneAddr = addr - kAllocaRedzoneSize;
  uptr PartialRzAddr = addr + size;
  uptr RightRzAddr = (PartialRzAddr + kAllocaRedzoneMask) & ~kAllocaRedzoneMask;
  uptr PartialRzAligned = PartialRzAddr & ~(ASAN_SHADOW_GRANULARITY - 1);
  FastPoisonShadow(LeftRedzoneAddr, kAllocaRedzoneSize, kAsanAllocaLeftMagic);
  FastPoisonShadowPartialRightRedzone(
      PartialRzAligned, PartialRzAddr % ASAN_SHADOW_GRANULARITY,
      RightRzAddr - PartialRzAligned, kAsanAllocaRightMagic);
  FastPoisonShadow(RightRzAddr, kAllocaRedzoneSize, kAsanAllocaRightMagic);
}

SANITIZER_INTERFACE_ATTRIBUTE
void __asan_allocas_unpoison(uptr top, uptr bottom) {
  if ((!top) || (top > bottom))
    return;
  REAL(memset)(reinterpret_cast<void*>(MemToShadow(top)), 0,
               (bottom - top) / ASAN_SHADOW_GRANULARITY);
}

SANITIZER_INTERFACE_ATTRIBUTE
void __asan_suppress_fake_stack() { return SuppressFakeStack(); }
SANITIZER_INTERFACE_ATTRIBUTE
void __asan_unsuppress_fake_stack() { return UnsuppressFakeStack(); }
}  // extern "C"
