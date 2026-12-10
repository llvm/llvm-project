//===-- wrappers_c_test.cpp -------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "common.h"
#include "memtag.h"
#include "report_linux.h"
#include "scudo/interface.h"
#include "tests/scudo_unit_test.h"

#include <errno.h>
#include <limits.h>
#include <malloc.h>
#include <set>
#include <stdlib.h>
#include <unistd.h>
#include <vector>

#ifndef __GLIBC_PREREQ
#define __GLIBC_PREREQ(x, y) 0
#endif

#if SCUDO_FUCHSIA
// Enable all checks that can cause aborts.
#define VERIFY_FREE_SIZED_DEATH 1
#define VERIFY_FREE_SIZED_TYPE_DEATH 1
#define VERIFY_FREE_ALIGNED_SIZED_DEATH 1
#define VERIFY_FREE_ALIGNED_SIZED_TYPE_DEATH 1

// Fuchsia only has valloc
#define HAVE_VALLOC 1
#elif SCUDO_ANDROID
// Android only has pvalloc/valloc on 32 bit
#if !defined(__LP64__)
#define HAVE_PVALLOC 1
#define HAVE_VALLOC 1
#endif // !defined(__LP64__)
#else
// All others assumed to support both functions.
#define HAVE_PVALLOC 1
#define HAVE_VALLOC 1
#endif

// GWP-Asan doesn't do these checks.
#if defined(GWP_ASAN_HOOKS)
#undef VERIFY_FREE_SIZED_DEATH
#undef VERIFY_FREE_SIZED_TYPE_DEATH
#undef VERIFY_FREE_ALIGNED_SIZED_DEATH
#undef VERIFY_FREE_ALIGNED_SIZED_TYPE_DEATH
#endif

#ifndef VERIFY_FREE_SIZED_DEATH
#define VERIFY_FREE_SIZED_DEATH 0
#endif

#ifndef VERIFY_FREE_SIZED_TYPE_DEATH
#define VERIFY_FREE_SIZED_TYPE_DEATH 0
#endif

#ifndef VERIFY_FREE_ALIGNED_SIZED_DEATH
#define VERIFY_FREE_ALIGNED_SIZED_DEATH 0
#endif

#ifndef VERIFY_FREE_ALIGNED_SIZED_TYPE_DEATH
#define VERIFY_FREE_ALIGNED_SIZED_TYPE_DEATH 0
#endif

extern "C" {
void malloc_enable(void);
void malloc_disable(void);
#if !SCUDO_FUCHSIA && !SCUDO_ANDROID
int malloc_abandon_freelists(void);
#endif
int malloc_iterate(uintptr_t base, size_t size,
                   void (*callback)(uintptr_t base, size_t size, void *arg),
                   void *arg);
void free_sized(void *ptr, size_t size);
void free_aligned_sized(void *ptr, size_t alignment, size_t size);
void *reallocarray(void *ptr, size_t nmemb, size_t size);
void *valloc(size_t size);
void *pvalloc(size_t size);

#ifndef SCUDO_ENABLE_HOOKS_TESTS
#define SCUDO_ENABLE_HOOKS_TESTS 0
#endif

#if (SCUDO_ENABLE_HOOKS_TESTS == 1) && (SCUDO_ENABLE_HOOKS == 0)
#error "Hooks tests should have hooks enabled as well!"
#endif

struct AllocContext {
  void *Ptr;
  size_t Size;
};
struct DeallocContext {
  void *Ptr;
};
struct ReallocContext {
  void *AllocPtr;
  void *DeallocPtr;
  size_t Size;
};
static AllocContext AC;
static DeallocContext DC;
static ReallocContext RC;

#if (SCUDO_ENABLE_HOOKS_TESTS == 1)
__attribute__((visibility("default"))) void __scudo_allocate_hook(void *Ptr,
                                                                  size_t Size) {
  AC.Ptr = Ptr;
  AC.Size = Size;
}
__attribute__((visibility("default"))) void __scudo_deallocate_hook(void *Ptr) {
  DC.Ptr = Ptr;
}
__attribute__((visibility("default"))) void
__scudo_realloc_allocate_hook(void *OldPtr, void *NewPtr, size_t Size) {
  // Verify that __scudo_realloc_deallocate_hook is called first and set the
  // right pointer.
  EXPECT_EQ(OldPtr, RC.DeallocPtr);
  RC.AllocPtr = NewPtr;
  RC.Size = Size;

  // Note that this is only used for testing. In general, only one pair of hooks
  // will be invoked in `realloc`. if __scudo_realloc_*_hook are not defined,
  // it'll call the general hooks only. To make the test easier, we call the
  // general one here so that either case (whether __scudo_realloc_*_hook are
  // defined) will be verified without separating them into different tests.
  __scudo_allocate_hook(NewPtr, Size);
}
__attribute__((visibility("default"))) void
__scudo_realloc_deallocate_hook(void *Ptr) {
  RC.DeallocPtr = Ptr;

  // See the comment in the __scudo_realloc_allocate_hook above.
  __scudo_deallocate_hook(Ptr);
}
#endif // (SCUDO_ENABLE_HOOKS_TESTS == 1)
}

class ScudoWrappersCTest : public Test {
protected:
  void SetUp() override {
    if (SCUDO_ENABLE_HOOKS && !SCUDO_ENABLE_HOOKS_TESTS)
      printf("Hooks are enabled but hooks tests are disabled.\n");
  }

  void invalidateHookPtrs() {
    if (SCUDO_ENABLE_HOOKS_TESTS) {
      void *InvalidPtr = reinterpret_cast<void *>(0xdeadbeef);
      AC.Ptr = InvalidPtr;
      DC.Ptr = InvalidPtr;
      RC.AllocPtr = RC.DeallocPtr = InvalidPtr;
    }
  }
  void verifyAllocHookPtr(UNUSED void *Ptr) {
    if (SCUDO_ENABLE_HOOKS_TESTS)
      EXPECT_EQ(Ptr, AC.Ptr);
  }
  void verifyAllocHookSize(UNUSED size_t Size) {
    if (SCUDO_ENABLE_HOOKS_TESTS)
      EXPECT_EQ(Size, AC.Size);
  }
  void verifyDeallocHookPtr(UNUSED void *Ptr) {
    if (SCUDO_ENABLE_HOOKS_TESTS)
      EXPECT_EQ(Ptr, DC.Ptr);
  }
  void verifyReallocHookPtrs(UNUSED void *OldPtr, void *NewPtr, size_t Size) {
    if (SCUDO_ENABLE_HOOKS_TESTS) {
      EXPECT_EQ(OldPtr, RC.DeallocPtr);
      EXPECT_EQ(NewPtr, RC.AllocPtr);
      EXPECT_EQ(Size, RC.Size);
    }
  }
};
using ScudoWrappersCDeathTest = ScudoWrappersCTest;

// Note that every C allocation function in the test binary will be fulfilled
// by Scudo (this includes the gtest APIs, etc.), which is a test by itself.
// But this might also lead to unexpected side-effects, since the allocation and
// deallocation operations in the TEST functions will coexist with others (see
// the EXPECT_DEATH comment below).

// We have to use a small quarantine to make sure that our double-free tests
// trigger. Otherwise EXPECT_DEATH ends up reallocating the chunk that was just
// freed (this depends on the size obviously) and the following free succeeds.

static const size_t Size = 100U;

TEST_F(ScudoWrappersCDeathTest, Malloc) {
  void *P = malloc(Size);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size, malloc_usable_size(P));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % FIRST_32_SECOND_64(8U, 16U), 0U);
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);

  // An update to this warning in Clang now triggers in this line, but it's ok
  // because the check is expecting a bad pointer and should fail.
#if defined(__has_warning) && __has_warning("-Wfree-nonheap-object")
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfree-nonheap-object"
#endif
  SCUDO_EXPECT_DEATH(
      free(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(P) | 1U)), "");
#if defined(__has_warning) && __has_warning("-Wfree-nonheap-object")
#pragma GCC diagnostic pop
#endif

  free(P);
  verifyDeallocHookPtr(P);

  // Verify a double free causes an abort.
  // Don't simply free(P) since EXPECT_DEATH will do a number of
  // allocations before creating a new process. There is a possibility
  // that the previously freed P is reused, therefore, in the new
  // process doing free(P) is not a double free.
  SCUDO_EXPECT_DEATH(
      {
        // Note: volatile here prevents the calls from being optimized out.
        void *volatile Ptr = malloc(Size);
        free(Ptr);
        free(Ptr);
      },
      "");

  P = malloc(0U);
  EXPECT_NE(P, nullptr);
  free(P);

  errno = 0;
  EXPECT_EQ(malloc(SIZE_MAX), nullptr);
  EXPECT_EQ(errno, ENOMEM);
}

TEST_F(ScudoWrappersCTest, Calloc) {
  void *P = calloc(1U, Size);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size, malloc_usable_size(P));
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);
  for (size_t I = 0; I < Size; I++)
    EXPECT_EQ((reinterpret_cast<uint8_t *>(P))[I], 0U);
  free(P);
  verifyDeallocHookPtr(P);

  P = calloc(1U, 0U);
  EXPECT_NE(P, nullptr);
  free(P);
  P = calloc(0U, 1U);
  EXPECT_NE(P, nullptr);
  free(P);

  errno = 0;
  EXPECT_EQ(calloc(SIZE_MAX, 1U), nullptr);
  EXPECT_EQ(errno, ENOMEM);
  errno = 0;
  EXPECT_EQ(calloc(static_cast<size_t>(LONG_MAX) + 1U, 2U), nullptr);
  if (SCUDO_ANDROID)
    EXPECT_EQ(errno, ENOMEM);
  errno = 0;
  EXPECT_EQ(calloc(SIZE_MAX, SIZE_MAX), nullptr);
  EXPECT_EQ(errno, ENOMEM);
}

TEST_F(ScudoWrappersCTest, SmallAlign) {
  // Allocating pointers by the powers of 2 from 1 to 0x10000
  // Using powers of 2 due to memalign using powers of 2 and test more sizes
  constexpr size_t MaxSize = 0x10000;
  std::vector<void *> ptrs;
  // Reserving space to prevent further allocation during the test
  ptrs.reserve((scudo::getLeastSignificantSetBitIndex(MaxSize) + 1) *
               (scudo::getLeastSignificantSetBitIndex(MaxSize) + 1) * 3);
  for (size_t Size = 1; Size <= MaxSize; Size <<= 1) {
    for (size_t Align = 1; Align <= MaxSize; Align <<= 1) {
      for (size_t Count = 0; Count < 3; ++Count) {
        void *P = memalign(Align, Size);
        EXPECT_TRUE(reinterpret_cast<uintptr_t>(P) % Align == 0);
        ptrs.push_back(P);
      }
    }
  }
  for (void *ptr : ptrs)
    free(ptr);
}

TEST_F(ScudoWrappersCTest, Memalign) {
  void *P;
  for (size_t I = FIRST_32_SECOND_64(2U, 3U); I <= 18U; I++) {
    const size_t Alignment = 1U << I;

    P = memalign(Alignment, Size);
    EXPECT_NE(P, nullptr);
    EXPECT_LE(Size, malloc_usable_size(P));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % Alignment, 0U);
    verifyAllocHookPtr(P);
    verifyAllocHookSize(Size);
    free(P);
    verifyDeallocHookPtr(P);

    P = nullptr;
    EXPECT_EQ(posix_memalign(&P, Alignment, Size), 0);
    EXPECT_NE(P, nullptr);
    EXPECT_LE(Size, malloc_usable_size(P));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % Alignment, 0U);
    verifyAllocHookPtr(P);
    verifyAllocHookSize(Size);
    free(P);
    verifyDeallocHookPtr(P);
  }

  EXPECT_EQ(memalign(4096U, SIZE_MAX), nullptr);
  EXPECT_EQ(posix_memalign(&P, 15U, Size), EINVAL);
  EXPECT_EQ(posix_memalign(&P, 4096U, SIZE_MAX), ENOMEM);
}

TEST_F(ScudoWrappersCTest, AlignedAlloc) {
  const size_t Alignment = 4096U;
  void *P = aligned_alloc(Alignment, Alignment * 4U);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Alignment * 4U, malloc_usable_size(P));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % Alignment, 0U);
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Alignment * 4U);
  free(P);
  verifyDeallocHookPtr(P);

  // The aligned_alloc standard was relaxed, so verify that Size not a multiple
  // of Alignment works.
  P = aligned_alloc(Alignment, Size);
  EXPECT_NE(P, nullptr);
  free(P);

#if defined(__has_warning) && __has_warning("-Wnon-power-of-two-alignment")
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-power-of-two-alignment"
#endif
  // Verify that a non-power of two alignment fails.
  errno = 0;
  P = aligned_alloc(13, Size);
  EXPECT_EQ(P, nullptr);
  EXPECT_EQ(errno, EINVAL);
#if defined(__has_warning) && __has_warning("-Wnon-power-of-two-alignment")
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-power-of-two-alignment"
#endif
}

TEST_F(ScudoWrappersCDeathTest, Realloc) {
  invalidateHookPtrs();
  // realloc(nullptr, N) is malloc(N)
  void *P = realloc(nullptr, Size);
  EXPECT_NE(P, nullptr);
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);
  free(P);
  verifyDeallocHookPtr(P);

  invalidateHookPtrs();
  P = malloc(Size);
  EXPECT_NE(P, nullptr);
  // realloc(P, 0U) is free(P) and returns nullptr
  EXPECT_EQ(realloc(P, 0U), nullptr);
  verifyDeallocHookPtr(P);

  P = malloc(Size);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size, malloc_usable_size(P));
  memset(P, 0x42, Size);

  invalidateHookPtrs();
  void *OldP = P;
  P = realloc(P, Size * 2U);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size * 2U, malloc_usable_size(P));
  for (size_t I = 0; I < Size; I++)
    EXPECT_EQ(0x42, (reinterpret_cast<uint8_t *>(P))[I]);
  if (OldP == P) {
    verifyDeallocHookPtr(OldP);
    verifyAllocHookPtr(OldP);
  } else {
    verifyAllocHookPtr(P);
    verifyAllocHookSize(Size * 2U);
    verifyDeallocHookPtr(OldP);
  }
  verifyReallocHookPtrs(OldP, P, Size * 2U);

  invalidateHookPtrs();
  OldP = P;
  P = realloc(P, Size / 2U);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size / 2U, malloc_usable_size(P));
  for (size_t I = 0; I < Size / 2U; I++)
    EXPECT_EQ(0x42, (reinterpret_cast<uint8_t *>(P))[I]);
  if (OldP == P) {
    verifyDeallocHookPtr(OldP);
    verifyAllocHookPtr(OldP);
  } else {
    verifyAllocHookPtr(P);
    verifyAllocHookSize(Size / 2U);
  }
  verifyReallocHookPtrs(OldP, P, Size / 2U);
  free(P);

  SCUDO_EXPECT_DEATH(P = realloc(P, Size), "");

  errno = 0;
  EXPECT_EQ(realloc(nullptr, SIZE_MAX), nullptr);
  EXPECT_EQ(errno, ENOMEM);
  P = malloc(Size);
  EXPECT_NE(P, nullptr);
  errno = 0;
  EXPECT_EQ(realloc(P, SIZE_MAX), nullptr);
  EXPECT_EQ(errno, ENOMEM);
  free(P);
}

TEST_F(ScudoWrappersCTest, Reallocarray) {
  // reallocarray is effectively a wrapper around realloc, so we don't have
  // as much coverage here - simply provide a sanity check that reallocarray
  // preserves memory contents and properly checks for overflow.
  void *P = malloc(Size);
  EXPECT_NE(P, nullptr);
  memset(P, 0x42, Size);

  invalidateHookPtrs();
  void *OldP = P;
  P = reallocarray(P, 2U, Size);
  EXPECT_NE(P, nullptr);
  for (size_t I = 0; I < Size; I++)
    EXPECT_EQ(0x42, (reinterpret_cast<uint8_t *>(P))[I]);
  if (OldP == P) {
    verifyDeallocHookPtr(OldP);
    verifyAllocHookPtr(OldP);
  } else {
    verifyAllocHookPtr(P);
    verifyAllocHookSize(Size * 2U);
    verifyDeallocHookPtr(OldP);
  }
  verifyReallocHookPtrs(OldP, P, Size * 2U);

  errno = 0;
  EXPECT_EQ(reallocarray(P, SIZE_MAX - 1, SIZE_MAX - 1), nullptr);
  EXPECT_EQ(errno, ENOMEM);
}

TEST_F(ScudoWrappersCTest, MallocFreeSized) {
  void *P = malloc(Size);
  EXPECT_NE(P, nullptr);
  const size_t UsableSize = malloc_usable_size(P);
  EXPECT_LE(Size, UsableSize);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % FIRST_32_SECOND_64(8U, 16U), 0U);
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);

  if constexpr (VERIFY_FREE_SIZED_DEATH) {
    // Verify abort on incorrect size.
    // NOTE: The size allowed is anything from Size to UsableSize inclusive.
    SCUDO_EXPECT_DEATH(free_sized(P, Size - 1), "");
    SCUDO_EXPECT_DEATH(free_sized(P, UsableSize + 1), "");

    // An update to this warning in Clang now triggers in this line, but it's ok
    // because the check is expecting a bad pointer and should fail.
#if defined(__has_warning) && __has_warning("-Wfree-nonheap-object")
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfree-nonheap-object"
#endif
    SCUDO_EXPECT_DEATH(free_sized(reinterpret_cast<void *>(
                                      reinterpret_cast<uintptr_t>(P) | 1U),
                                  Size),
                       "");
#if defined(__has_warning) && __has_warning("-Wfree-nonheap-object")
#pragma GCC diagnostic pop
#endif
  }

  free_sized(P, Size);
  verifyDeallocHookPtr(P);

  if constexpr (VERIFY_FREE_SIZED_DEATH)
    SCUDO_EXPECT_DEATH(free_sized(P, Size), "");
}

TEST_F(ScudoWrappersCTest, AlignedAllocFreeAlignedSized) {
  const size_t Alignment = 4096U;
  const size_t Size = Alignment * 4U;
  void *P = aligned_alloc(Alignment, Size);
  EXPECT_NE(P, nullptr);
  const size_t UsableSize = malloc_usable_size(P);
  EXPECT_LE(Size, UsableSize);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % Alignment, 0U);
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);

  if constexpr (VERIFY_FREE_ALIGNED_SIZED_DEATH) {
    // Verify abort on incorrect size.
    // NOTE: The size allowed is anything from Size to UsableSize inclusive.
    SCUDO_EXPECT_DEATH(free_aligned_sized(P, Alignment, Size - 1), "");
    SCUDO_EXPECT_DEATH(free_aligned_sized(P, Alignment, UsableSize + 1), "");
    // Verify abort on unaligned value.
    SCUDO_EXPECT_DEATH(free_aligned_sized(P, 3, Size), "");

    // An update to this warning in Clang now triggers in this line, but it's ok
    // because the check is expecting a bad pointer and should fail.
#if defined(__has_warning) && __has_warning("-Wfree-nonheap-object")
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfree-nonheap-object"
#endif
    // Verify abort on bad pointer.
    SCUDO_EXPECT_DEATH(
        free_aligned_sized(
            reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(P) | 1U),
            Alignment, Size),
        "");
#if defined(__has_warning) && __has_warning("-Wfree-nonheap-object")
#pragma GCC diagnostic pop
#endif
  }

  free_aligned_sized(P, Alignment, Size);
  verifyDeallocHookPtr(P);
  SCUDO_EXPECT_DEATH(free_aligned_sized(P, Alignment, Size), "");
}

TEST_F(ScudoWrappersCDeathTest, MallocFreeAlignedSized) {
  void *P = malloc(Size);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size, malloc_usable_size(P));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % FIRST_32_SECOND_64(8U, 16U), 0U);
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);

  if constexpr (VERIFY_FREE_ALIGNED_SIZED_TYPE_DEATH) {
    // Verify abort on type mismatch (unaligned alloc/aligned free).
    SCUDO_EXPECT_DEATH(free_aligned_sized(P, 8, Size), "");
  }

  free_sized(P, Size);
  verifyDeallocHookPtr(P);
}

TEST_F(ScudoWrappersCDeathTest, AlignedAllocFreeSized) {
  const size_t Alignment = 4096U;
  const size_t Size = Alignment * 4U;
  void *P = aligned_alloc(Alignment, Size);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size, malloc_usable_size(P));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % Alignment, 0U);
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);

  if constexpr (VERIFY_FREE_SIZED_TYPE_DEATH) {
    // Verify abort on type mismatch (aligned alloc/unaligned free).
    SCUDO_EXPECT_DEATH(free_sized(P, Size), "");
  }

  free_aligned_sized(P, Alignment, Size);
  verifyDeallocHookPtr(P);
}

TEST_F(ScudoWrappersCDeathTest, PosixMemalignFreeSized) {
  const size_t Alignment = 4096U;
  const size_t Size = Alignment * 4U;
  void *P;
  EXPECT_EQ(posix_memalign(&P, Alignment, Size), 0);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size, malloc_usable_size(P));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % Alignment, 0U);
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);

  if constexpr (VERIFY_FREE_SIZED_TYPE_DEATH) {
    // Verify abort on type mismatch (aligned alloc/unaligned free).
    SCUDO_EXPECT_DEATH(free_sized(P, Size), "");
  }

  free(P);
  verifyDeallocHookPtr(P);
}

TEST_F(ScudoWrappersCDeathTest, MemalignFreeSized) {
  const size_t Alignment = 4096U;
  const size_t Size = Alignment * 4U;
  void *P = memalign(Alignment, Size);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size, malloc_usable_size(P));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) % Alignment, 0U);
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);

  if constexpr (VERIFY_FREE_SIZED_TYPE_DEATH) {
    // Verify abort on type mismatch (aligned alloc/unaligned free).
    SCUDO_EXPECT_DEATH(free_sized(P, Size), "");
  }

  free(P);
  verifyDeallocHookPtr(P);
}

#if HAVE_PVALLOC
TEST_F(ScudoWrappersCDeathTest, PvallocFreeSized) {
  const size_t Size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  void *P = pvalloc(Size);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size, malloc_usable_size(P));
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);

  if constexpr (VERIFY_FREE_SIZED_TYPE_DEATH) {
    // Verify abort on type mismatch (aligned alloc/unaligned free).
    SCUDO_EXPECT_DEATH(free_sized(P, Size), "");
  }

  free(P);
  verifyDeallocHookPtr(P);
}
#endif

#if HAVE_VALLOC
TEST_F(ScudoWrappersCDeathTest, VallocFreeSized) {
  const size_t Size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  void *P = valloc(Size);
  EXPECT_NE(P, nullptr);
  EXPECT_LE(Size, malloc_usable_size(P));
  verifyAllocHookPtr(P);
  verifyAllocHookSize(Size);

  if constexpr (VERIFY_FREE_SIZED_TYPE_DEATH) {
    // Verify abort on type mismatch (aligned alloc/unaligned free).
    SCUDO_EXPECT_DEATH(free_sized(P, Size), "");
  }

  free(P);
  verifyDeallocHookPtr(P);
}
#endif

#if !SCUDO_FUCHSIA
TEST_F(ScudoWrappersCTest, MallOpt) {
  errno = 0;
  EXPECT_EQ(mallopt(-1000, 1), 0);
  // mallopt doesn't set errno.
  EXPECT_EQ(errno, 0);

  EXPECT_EQ(mallopt(M_PURGE, 0), 1);

  EXPECT_EQ(mallopt(M_DECAY_TIME, 1), 1);
  EXPECT_EQ(mallopt(M_DECAY_TIME, 0), 1);
  EXPECT_EQ(mallopt(M_DECAY_TIME, 1), 1);
  EXPECT_EQ(mallopt(M_DECAY_TIME, 0), 1);

  if (SCUDO_ANDROID) {
    EXPECT_EQ(mallopt(M_CACHE_COUNT_MAX, 100), 1);
    EXPECT_EQ(mallopt(M_CACHE_SIZE_MAX, 1024 * 1024 * 2), 1);
    EXPECT_EQ(mallopt(M_TSDS_COUNT_MAX, 10), 1);
    EXPECT_EQ(mallopt(M_CACHE_RESIDENT_BYTES_MAX, 1024 * 1024 * 14), 1);
  }
}

// On Android, scudo_wrappers_unit_tests links dynamically against Bionic's
// libc.so, which hides scudo_malloc_* internal entry points and exposes this
// operation via android_mallopt(M_ABANDON_FREELISTS, ...), tested in Bionic's
// malloc_test.cpp.
#if !SCUDO_ANDROID
TEST_F(ScudoWrappersCTest, AbandonFreeLists) {
  const size_t PageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t AllocSize = 48U;
  auto Untag = [](void *P) -> uintptr_t {
    const uintptr_t U = reinterpret_cast<uintptr_t>(P);
    return scudo::archSupportsMemoryTagging() ? scudo::untagPointer(U) : U;
  };
  std::vector<void *> Old;
  for (size_t I = 0; I < 256U; ++I) {
    void *P = malloc(AllocSize);
    ASSERT_NE(P, nullptr);
    Old.push_back(P);
  }
  std::set<uintptr_t> Freed;
  std::set<uintptr_t> OldPages;
  for (size_t I = 0; I < Old.size(); ++I) {
    const uintptr_t U = Untag(Old[I]);
    OldPages.insert(U / PageSize);
    OldPages.insert((U + AllocSize - 1) / PageSize);
    if ((I % 2) == 0) {
      free(Old[I]);
      Freed.insert(U);
    }
  }

  pid_t Pid = fork();
  ASSERT_GE(Pid, 0) << strerror(errno);
  if (Pid == 0) {
    const int Res = malloc_abandon_freelists();
#if defined(__LP64__)
    if (Res != 1)
      _exit(1);
#else
    if (Res != 0)
      _exit(1);
#endif
    std::vector<void *> ChildAllocs;
    for (size_t I = 0; I < 256U; ++I) {
      void *P = malloc(AllocSize);
      if (!P)
        _exit(2);
      memset(P, 0x5A, AllocSize);
      const uintptr_t U = Untag(P);
#if defined(__LP64__)
      if (Freed.count(U) != 0U || OldPages.count(U / PageSize) != 0U)
        _exit(3);
#endif
      ChildAllocs.push_back(P);
    }
    for (void *P : ChildAllocs)
      free(P);
    if (mallopt(M_PURGE_ALL, 0) != 1)
      _exit(4);
    for (size_t I = 0; I < 256U; ++I) {
      void *P = malloc(AllocSize);
      if (!P)
        _exit(5);
      const uintptr_t U = Untag(P);
#if defined(__LP64__)
      if (Freed.count(U) != 0U)
        _exit(6);
#endif
      free(P);
    }
    for (size_t I = 1; I < Old.size(); I += 2)
      free(Old[I]);
    _exit(0);
  }

  int Status = 0;
  ASSERT_EQ(waitpid(Pid, &Status, 0), Pid);
  EXPECT_TRUE(WIFEXITED(Status));
  EXPECT_EQ(WEXITSTATUS(Status), 0);

  // Verify the parent allocator remains healthy after the child runs.
  std::vector<void *> ParentPostFork;
  ParentPostFork.reserve(64U);
  for (size_t I = 0; I < 64U; ++I) {
    void *P = malloc(AllocSize);
    ASSERT_NE(P, nullptr);
    memset(P, 0xA5, AllocSize);
    ParentPostFork.push_back(P);
  }
  for (void *P : ParentPostFork)
    free(P);

  for (size_t I = 1; I < Old.size(); I += 2)
    free(Old[I]);
}
#endif
#endif

TEST_F(ScudoWrappersCTest, OtherAlloc) {
#if HAVE_PVALLOC
  const size_t PageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));

  void *P = pvalloc(Size);
  EXPECT_NE(P, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) & (PageSize - 1), 0U);
  EXPECT_LE(PageSize, malloc_usable_size(P));
  verifyAllocHookPtr(P);
  // Size will be rounded up to PageSize.
  verifyAllocHookSize(PageSize);
  free(P);
  verifyDeallocHookPtr(P);

  EXPECT_EQ(pvalloc(SIZE_MAX), nullptr);

  P = pvalloc(Size);
  EXPECT_NE(P, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(P) & (PageSize - 1), 0U);
  free(P);
#endif

#if HAVE_VALLOC
  EXPECT_EQ(valloc(SIZE_MAX), nullptr);
#endif
}

template<typename FieldType>
void MallInfoTest() {
  // mallinfo is deprecated.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  const FieldType BypassQuarantineSize = 1024U;
  struct mallinfo MI = mallinfo();
  FieldType Allocated = MI.uordblks;
  void *P = malloc(BypassQuarantineSize);
  EXPECT_NE(P, nullptr);
  MI = mallinfo();
  EXPECT_GE(MI.uordblks, Allocated + BypassQuarantineSize);
  EXPECT_GT(MI.hblkhd, static_cast<FieldType>(0));
  FieldType Free = MI.fordblks;
  free(P);
  MI = mallinfo();
  EXPECT_GE(MI.fordblks, Free + BypassQuarantineSize);
#pragma clang diagnostic pop
}

#if !SCUDO_FUCHSIA
TEST_F(ScudoWrappersCTest, MallInfo) {
#if SCUDO_ANDROID
  // Android accidentally set the fields to size_t instead of int.
  MallInfoTest<size_t>();
#else
  MallInfoTest<int>();
#endif
}
#endif

#if __GLIBC_PREREQ(2, 33) || SCUDO_ANDROID
TEST_F(ScudoWrappersCTest, MallInfo2) {
  const size_t BypassQuarantineSize = 1024U;
  struct mallinfo2 MI = mallinfo2();
  size_t Allocated = MI.uordblks;
  void *P = malloc(BypassQuarantineSize);
  EXPECT_NE(P, nullptr);
  MI = mallinfo2();
  EXPECT_GE(MI.uordblks, Allocated + BypassQuarantineSize);
  EXPECT_GT(MI.hblkhd, 0U);
  size_t Free = MI.fordblks;
  free(P);
  MI = mallinfo2();
  EXPECT_GE(MI.fordblks, Free + BypassQuarantineSize);
}
#endif

static uintptr_t BoundaryP;
static size_t Count;

static void callback(uintptr_t Base, UNUSED size_t Size, UNUSED void *Arg) {
  if (scudo::archSupportsMemoryTagging()) {
    Base = scudo::untagPointer(Base);
    BoundaryP = scudo::untagPointer(BoundaryP);
  }
  if (Base == BoundaryP)
    Count++;
}

// Verify that a block located on an iteration boundary is not mis-accounted.
// To achieve this, we allocate a chunk for which the backing block will be
// aligned on a page, then run the malloc_iterate on both the pages that the
// block is a boundary for. It must only be seen once by the callback function.
TEST_F(ScudoWrappersCTest, MallocIterateBoundary) {
  const size_t PageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
#if SCUDO_ANDROID
  // Android uses a 16 byte alignment for both 32 bit and 64 bit.
  const size_t BlockDelta = 16U;
#else
  const size_t BlockDelta = FIRST_32_SECOND_64(8U, 16U);
#endif
  const size_t SpecialSize = PageSize - BlockDelta;

  // We aren't guaranteed that any size class is exactly a page wide. So we need
  // to keep making allocations until we get an allocation that starts exactly
  // on a page boundary. The BlockDelta value is expected to be the number of
  // bytes to subtract from a returned pointer to get to the actual start of
  // the pointer in the size class. In practice, this means BlockDelta should
  // be set to the minimum alignment in bytes for the allocation.
  //
  // With a 16-byte block alignment and 4096-byte page size, each allocation has
  // a probability of (1 - (16/4096)) of failing to meet the alignment
  // requirements, and the probability of failing 65536 times is
  // (1 - (16/4096))^65536 < 10^-112. So if we still haven't succeeded after
  // 65536 tries, give up.
  uintptr_t Block;
  void *P = nullptr;
  for (unsigned I = 0; I != 65536; ++I) {
    void *PrevP = P;
    P = malloc(SpecialSize);
    EXPECT_NE(P, nullptr);
    *reinterpret_cast<void **>(P) = PrevP;
    BoundaryP = reinterpret_cast<uintptr_t>(P);
    Block = BoundaryP - BlockDelta;
    if ((Block & (PageSize - 1)) == 0U)
      break;
  }
  EXPECT_EQ((Block & (PageSize - 1)), 0U);

  Count = 0U;
  malloc_disable();
  malloc_iterate(Block - PageSize, PageSize, callback, nullptr);
  malloc_iterate(Block, PageSize, callback, nullptr);
  malloc_enable();
  EXPECT_EQ(Count, 1U);

  while (P) {
    void *NextP = *reinterpret_cast<void **>(P);
    free(P);
    P = NextP;
  }
}

// Fuchsia doesn't have alarm, fork or malloc_info.
#if !SCUDO_FUCHSIA
TEST_F(ScudoWrappersCDeathTest, MallocDisableDeadlock) {
  // We expect heap operations within a disable/enable scope to deadlock.
  SCUDO_EXPECT_DEATH(
      {
        void *P = malloc(Size);
        EXPECT_NE(P, nullptr);
        free(P);
        malloc_disable();
        alarm(1);
        P = malloc(Size);
        malloc_enable();
      },
      "");
}

// Only implmented on linux based OSes.
#if SCUDO_LINUX || SCUDO_ANDROID || SCUDO_TRUSTY
#if SCUDO_ANDROID || SCUDO_TRUSTY
// On Android and Trusty, it will always display a description string.
#define ERROR_DESC_STRING "\\(error desc=.*\\)"
#else
// Elsewhere the description is only available with glibc >= 2.32 (at the
// runtime's build time), otherwise the errno value is printed.
#define ERROR_DESC_STRING "\\((error desc=.*|errno=.*)\\)"
#endif

// Reporting a map failure must not allocate, as it can happen while the
// allocator holds its own locks, e.g. when the initial reservation fails under
// a low RLIMIT_AS. glibc's strerror() allocates (through gettext), which used
// to deadlock. With the allocator disabled, any allocation blocks until the
// alarm kills the process, before the expected message is printed.
TEST_F(ScudoWrappersCDeathTest, ReportMapErrorDoesNotAllocate) {
  SCUDO_EXPECT_DEATH(
      {
        malloc_disable();
        alarm(5);
        errno = ENOMEM;
        scudo::reportMapError(1U << 20);
      },
      "Scudo ERROR: internal map failure " ERROR_DESC_STRING
      " requesting 1024KB");
}
#undef ERROR_DESC_STRING
#endif

TEST_F(ScudoWrappersCTest, MallocInfo) {
  // Use volatile so that the allocations don't get optimized away.
  void *volatile P1 = malloc(1234);
  void *volatile P2 = malloc(4321);

  char Buffer[16384];
  FILE *F = fmemopen(Buffer, sizeof(Buffer), "w+");
  EXPECT_NE(F, nullptr);
  errno = 0;
  EXPECT_EQ(malloc_info(0, F), 0);
  EXPECT_EQ(errno, 0);
  fclose(F);
  EXPECT_EQ(strncmp(Buffer, "<malloc version=\"scudo-", 23), 0);
  std::string expected;
  expected =
      "<alloc size=\"" + std::to_string(malloc_usable_size(P1)) + "\" count=\"";
  EXPECT_NE(nullptr, strstr(Buffer, expected.c_str()));
  expected =
      "<alloc size=\"" + std::to_string(malloc_usable_size(P2)) + "\" count=\"";
  EXPECT_NE(nullptr, strstr(Buffer, expected.c_str()));

  free(P1);
  free(P2);
}

TEST_F(ScudoWrappersCDeathTest, Fork) {
  void *P;
  pid_t Pid = fork();
  EXPECT_GE(Pid, 0) << strerror(errno);
  if (Pid == 0) {
    P = malloc(Size);
    EXPECT_NE(P, nullptr);
    memset(P, 0x42, Size);
    free(P);
    _exit(0);
  }
  waitpid(Pid, nullptr, 0);
  P = malloc(Size);
  EXPECT_NE(P, nullptr);
  memset(P, 0x42, Size);
  free(P);

  // fork should stall if the allocator has been disabled.
  SCUDO_EXPECT_DEATH(
      {
        malloc_disable();
        alarm(1);
        Pid = fork();
        EXPECT_GE(Pid, 0);
      },
      "");
}

static pthread_mutex_t Mutex;
static pthread_cond_t Conditional = PTHREAD_COND_INITIALIZER;
static bool Ready;

static void *enableMalloc(UNUSED void *Unused) {
  // Initialize the allocator for this thread.
  void *P = malloc(Size);
  EXPECT_NE(P, nullptr);
  memset(P, 0x42, Size);
  free(P);

  // Signal the main thread we are ready.
  pthread_mutex_lock(&Mutex);
  Ready = true;
  pthread_cond_signal(&Conditional);
  pthread_mutex_unlock(&Mutex);

  // Wait for the malloc_disable & fork, then enable the allocator again.
  sleep(1);
  malloc_enable();

  return nullptr;
}

TEST_F(ScudoWrappersCTest, DisableForkEnable) {
  pthread_t ThreadId;
  Ready = false;
  EXPECT_EQ(pthread_create(&ThreadId, nullptr, &enableMalloc, nullptr), 0);

  // Wait for the thread to be warmed up.
  pthread_mutex_lock(&Mutex);
  while (!Ready)
    pthread_cond_wait(&Conditional, &Mutex);
  pthread_mutex_unlock(&Mutex);

  // Disable the allocator and fork. fork should succeed after malloc_enable.
  malloc_disable();
  pid_t Pid = fork();
  EXPECT_GE(Pid, 0);
  if (Pid == 0) {
    void *P = malloc(Size);
    EXPECT_NE(P, nullptr);
    memset(P, 0x42, Size);
    free(P);
    _exit(0);
  }
  waitpid(Pid, nullptr, 0);
  EXPECT_EQ(pthread_join(ThreadId, 0), 0);
}

#endif // SCUDO_FUCHSIA
