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

FakeStack* FakeStack::Create(uptr stack_size_log) {
  static uptr kMinStackSizeLog = 16;
  static uptr kMaxStackSizeLog = FIRST_32_SECOND_64(24, 28);
  if (stack_size_log < kMinStackSizeLog)
    stack_size_log = kMinStackSizeLog;
  if (stack_size_log > kMaxStackSizeLog)
    stack_size_log = kMaxStackSizeLog;
  CHECK_LE(kMaxStackFrameSizeLog, stack_size_log);
  uptr size = RequiredSize(stack_size_log);
  uptr padded_size = size + kMaxStackFrameSize;
  void* true_res = reinterpret_cast<void*>(
      flags()->uar_noreserve ? MmapNoReserveOrDie(padded_size, "FakeStack")
                             : MmapOrDie(padded_size, "FakeStack"));
  // GetFrame() requires the property that
  // (res + kFlagsOffset + SizeRequiredForFlags(stack_size_log)) is aligned to
  // kMaxStackFrameSize.
  // We didn't use MmapAlignedOrDieOnFatalError, because it requires that the
  // *size* is a power of 2, which is an overly strong condition.
  static_assert(alignof(FakeStack) <= kMaxStackFrameSize);
  FakeStack* res = reinterpret_cast<FakeStack*>(
      RoundUpTo(
          (uptr)true_res + kFlagsOffset + SizeRequiredForFlags(stack_size_log),
          kMaxStackFrameSize) -
      kFlagsOffset - SizeRequiredForFlags(stack_size_log));
  res->true_start = true_res;
  res->stack_size_log_ = stack_size_log;
  res->gc_above_ = res->collected_up_to_ = ~(uptr)0;  // No garbage yet.
  u8* p = reinterpret_cast<u8*>(res);
  VReport(1,
          "T%d: FakeStack created: %p -- %p stack_size_log: %zd; "
          "mmapped %zdK, noreserve=%d, true_start: %p, start of first frame: "
          "%p\n",
          GetCurrentTidOrInvalid(), (void*)p,
          (void*)(p + FakeStack::RequiredSize(stack_size_log)), stack_size_log,
          size >> 10, flags()->uar_noreserve, res->true_start,
          (void*)res->GetFrame(stack_size_log, /*class_id*/ 0, /*pos*/ 0));
  return res;
}

void FakeStack::Destroy(int tid) {
  PoisonAll(0);
  if (Verbosity() >= 2) {
    InternalScopedString str;
    for (uptr class_id = 0; class_id < kNumberOfSizeClasses; class_id++)
      str.AppendF("%zd: %zd/%zd; ", class_id, hint_position_[class_id],
                  NumberOfFrames(stack_size_log(), class_id));
    Report("T%d: FakeStack destroyed: %s\n", tid, str.data());
  }
  uptr size = RequiredSize(stack_size_log_);
  uptr padded_size = size + kMaxStackFrameSize;
  FlushUnneededASanShadowMemory(reinterpret_cast<uptr>(true_start),
                                padded_size);
  UnmapOrDie(true_start, padded_size);
}

void FakeStack::PoisonAll(u8 magic) {
  PoisonShadow(reinterpret_cast<uptr>(this), RequiredSize(stack_size_log()),
               magic);
}

#if !defined(_MSC_VER) || defined(__clang__)
ALWAYS_INLINE USED
#endif
    FakeFrame* FakeStack::Allocate(uptr stack_size_log, uptr class_id,
                                   uptr real_stack, u32 call_site) {
  CHECK_LT(class_id, kNumberOfSizeClasses);
  if (UNLIKELY(real_stack > gc_above_))
    GC(real_stack, call_site);
  uptr& hint_position = hint_position_[class_id];
  const int num_iter = NumberOfFrames(stack_size_log, class_id);
  u8* flags = GetFlags(stack_size_log, class_id);
  for (int i = 0;; i++) {
    if (UNLIKELY(i == num_iter)) {
      // Some frames may have become garbage since the last GC.
      if (real_stack < collected_up_to_ || !GC(real_stack, call_site)) {
        gc_above_ = collected_up_to_;
        return nullptr;  // We are out of fake stack.
      }
      i = 0;
    }
    uptr pos = ModuloNumberOfFrames(stack_size_log, class_id, hint_position++);
    // This part is tricky. On one hand, checking and setting flags[pos]
    // should be atomic to ensure async-signal safety. But on the other hand,
    // if the signal arrives between checking and setting flags[pos], the
    // signal handler's fake stack will start from a different hint_position
    // and so will not touch this particular byte. So, it is safe to do this
    // with regular non-atomic load and store (at least I was not able to make
    // this code crash).
    if (flags[pos])
      continue;
    flags[pos] = 1;
    FakeFrame* res =
        reinterpret_cast<FakeFrame*>(GetFrame(stack_size_log, class_id, pos));
    res->real_stack = real_stack;
    *GetCallSite(stack_size_log, &flags[pos]) = call_site;
    *SavedFlagPtr(reinterpret_cast<uptr>(res), class_id) = &flags[pos];
    return res;
  }
}

uptr FakeStack::AddrIsInFakeStack(uptr ptr, uptr* frame_beg, uptr* frame_end) {
  uptr stack_size_log = this->stack_size_log();
  uptr beg = reinterpret_cast<uptr>(GetFrame(stack_size_log, 0, 0));
  uptr end = beg + SizeRequiredForFrames(stack_size_log);
  if (ptr < beg || ptr >= end)
    return 0;
  uptr class_id = (ptr - beg) >> stack_size_log;
  uptr base = beg + (class_id << stack_size_log);
  CHECK_LE(base, ptr);
  CHECK_LT(ptr, base + (((uptr)1) << stack_size_log));
  uptr pos = (ptr - base) >> (kMinStackFrameSizeLog + class_id);
  uptr res = base + pos * BytesInSizeClass(class_id);
  *frame_end = res + BytesInSizeClass(class_id);
  *frame_beg = res + sizeof(FakeFrame);
  return res;
}

void FakeStack::HandleNoReturn() {
  gc_above_ = collected_up_to_ = 0;
  gcs_left_ = kExtraGCsPerNoReturn;
}

// Calls fn(frame, class_id, flag) for every frame whose allocation flag is set.
template <typename Fn>
ALWAYS_INLINE void FakeStack::ForEachAllocatedFrame(Fn fn) {
  for (uptr class_id = 0; class_id < kNumberOfSizeClasses; class_id++) {
    u8* flags = GetFlags(stack_size_log(), class_id);
    const uptr n = NumberOfFrames(stack_size_log(), class_id);
    for (uptr i = 0; i < n; i++) {
      // Most flags are usually clear: skip 8 at once.
      if (i + sizeof(u64) <= n && IsAligned((uptr)&flags[i], sizeof(u64)) &&
          *reinterpret_cast<u64*>(&flags[i]) == 0) {
        i += sizeof(u64) - 1;
        continue;
      }
      if (!flags[i])
        continue;
      u8* frame = GetFrame(stack_size_log(), class_id, i);
      fn(reinterpret_cast<FakeFrame*>(frame), class_id, &flags[i]);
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
// After such an event we need to collect garbage frames. We do it based on
// their 'real_stack' values -- everything that is lower than the current
// real_stack is garbage. So is everything at the current real_stack that the
// same call site allocated. The frames of other call sites there may be live,
// as LTO can inline functions into each other after they are instrumented. We
// can't tell for the frames that are higher, e.g. an exception may still be
// unwinding them if a destructor got us here. So we collect again when a frame
// is allocated at the same height or higher, but only a few times, as each GC
// looks at all flags. After that, we only do so if we run out of frames.
// Returns true if it freed any frames.
NOINLINE bool FakeStack::GC(uptr real_stack, u32 call_site) {
  if (real_stack == collected_up_to_ && call_site == collected_by_)
    return false;  // The last GC already did this, e.g. for a call in a loop.
  AsanThread* curr_thread = GetCurrentThread();
  if (!curr_thread)
    return false;  // Try again when we have a thread.
  auto top = curr_thread->stack_top();
  auto bottom = curr_thread->stack_bottom();
  if (real_stack < bottom || real_stack > top)
    return false;  // Not the default stack.

  bool freed = false;
  ForEachAllocatedFrame([&](FakeFrame* ff, uptr class_id, u8* flag) {
    // GC only on the default stack.
    if (bottom < ff->real_stack &&
        (ff->real_stack < real_stack ||
         (ff->real_stack == real_stack &&
          *GetCallSite(stack_size_log(), flag) == call_site))) {
      *flag = 0;
      freed = true;
      // Poison the frame, so any access will be reported as UAR.
      SetShadow(reinterpret_cast<uptr>(ff), BytesInSizeClass(class_id),
                class_id, kAsanStackAfterReturnMagic);
    }
  });
  collected_up_to_ = real_stack;
  collected_by_ = call_site;
  // Another call site may still have garbage at this height.
  gc_above_ = gcs_left_ > 0 ? real_stack - 1 : ~(uptr)0;
  if (gcs_left_ > 0)
    gcs_left_--;
  return freed;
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
  FakeFrame* ff = fs->Allocate(fs->stack_size_log(), ClassId,
                               GET_CURRENT_FRAME(), (u32)GET_CALLER_PC());
  if (UNLIKELY(!ff))
    return 0;  // Out of fake stack.
  uptr ptr = reinterpret_cast<uptr>(ff);
  SetShadow<ClassId>(ptr, size, 0);
  return ptr;
}

template <uptr ClassId>
static ALWAYS_INLINE uptr OnMallocAlways(uptr size) {
  FakeStack* fs = GetFakeStackFastAlways();
  if (UNLIKELY(!fs))
    return 0;
  FakeFrame* ff = fs->Allocate(fs->stack_size_log(), ClassId,
                               GET_CURRENT_FRAME(), (u32)GET_CALLER_PC());
  if (UNLIKELY(!ff))
    return 0;  // Out of fake stack.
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
