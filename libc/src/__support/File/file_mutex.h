//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Dedicated compact recursive mutex for File streams.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_FILE_FILE_MUTEX_H
#define LLVM_LIBC_SRC___SUPPORT_FILE_FILE_MUTEX_H

#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

#if LIBC_THREAD_MODE == LIBC_THREAD_MODE_PLATFORM

#include "src/__support/macros/properties/os.h"

#ifdef LIBC_TARGET_OS_IS_LINUX

#include "hdr/stdint_proxy.h"
#include "hdr/types/pid_t.h"
#include "src/__support/CPP/atomic.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/libc_assert.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/threads/futex_utils.h"
#include "src/__support/threads/identifier.h"
#include "src/__support/threads/sleep.h"

#ifndef LIBC_COPT_RAW_MUTEX_DEFAULT_SPIN_COUNT
#define LIBC_COPT_RAW_MUTEX_DEFAULT_SPIN_COUNT 100
#endif

namespace LIBC_NAMESPACE_DECL {

// Compact 8-byte recursive mutex tailored for File streams.
//
// Compared to the general-purpose Mutex (which carries timed, robust,
// process-shared, error-checking, and priority-inheritance state), File only
// requires a process-private, non-timed, always-recursive lock. Packing the
// owner TID and waiters bit into the 32-bit futex word alongside a 32-bit
// recursion counter reduces per-stream lock storage to 8 bytes (align 4) on
// both 32-bit and 64-bit targets, and avoids atomic RMWs on recursive locks
// and unlocks.
class FileMutex {
  // Packed futex word layout:
  //   bits [30:0] : owner thread ID (0 when unlocked; valid Linux TIDs are
  //                 positive signed 32-bit values, so bit 31 is always 0)
  //   bit  31     : waiters flag (set when one or more threads may be parked)
  static constexpr FutexWordType UNLOCKED = 0;
  static constexpr FutexWordType WAITERS_BIT = FutexWordType{1} << 31;
  static constexpr FutexWordType OWNER_MASK = ~WAITERS_BIT;
  static constexpr unsigned SPIN_COUNT = LIBC_COPT_RAW_MUTEX_DEFAULT_SPIN_COUNT;

  static_assert(sizeof(FutexWordType) == 4 && cpp::is_unsigned_v<FutexWordType>,
                "FutexWordType must be an unsigned 32-bit integer.");
  static_assert(sizeof(pid_t) == sizeof(FutexWordType) &&
                    cpp::is_signed_v<pid_t>,
                "pid_t must be a signed 32-bit integer.");

  Futex state;
  // Owned exclusively by the thread whose TID is stored in |state|; accessed
  // non-atomically while the lock is held.
  uint32_t count;

  LIBC_INLINE static FutexWordType current_tid() {
    pid_t tid = internal::gettid();
    LIBC_ASSERT(tid > 0 && "Thread ID must be positive.");
    return static_cast<FutexWordType>(tid);
  }

  LIBC_INLINE FutexWordType spin(unsigned spin_count) const {
    FutexWordType cur;
    for (;;) {
      cur = state.load(cpp::MemoryOrder::RELAXED);
      if (cur == UNLOCKED || (cur & WAITERS_BIT) != 0 || spin_count == 0)
        return cur;
      sleep_briefly();
      --spin_count;
    }
  }

  LIBC_COLD LIBC_NOINLINE LIBC_INLINE void lock_slow(FutexWordType tid) {
    FutexWordType cur = spin(SPIN_COUNT);
    if (cur == UNLOCKED &&
        state.compare_exchange_strong(cur, tid, cpp::MemoryOrder::ACQUIRE,
                                      cpp::MemoryOrder::RELAXED)) {
      count = 1;
      return;
    }

    for (;;) {
      // Once contended, acquire with WAITERS_BIT set so any other parked
      // waiters are woken when this thread unlocks.
      if (cur == UNLOCKED) {
        if (state.compare_exchange_strong(cur, tid | WAITERS_BIT,
                                          cpp::MemoryOrder::ACQUIRE,
                                          cpp::MemoryOrder::RELAXED)) {
          count = 1;
          return;
        }
        continue;
      }

      if ((cur & WAITERS_BIT) == 0) {
        if (!state.compare_exchange_strong(cur, cur | WAITERS_BIT,
                                           cpp::MemoryOrder::RELAXED,
                                           cpp::MemoryOrder::RELAXED))
          continue;
        cur |= WAITERS_BIT;
      }

      state.wait(cur, /*timeout=*/cpp::nullopt, /*is_shared=*/false);
      cur = spin(SPIN_COUNT);
    }
  }

  LIBC_COLD LIBC_NOINLINE LIBC_INLINE void wake() {
    state.notify_one(/*is_shared=*/false);
  }

public:
  LIBC_INLINE constexpr FileMutex() : state(UNLOCKED), count(0) {}
  FileMutex(const FileMutex &) = delete;
  FileMutex &operator=(const FileMutex &) = delete;

  LIBC_INLINE void lock() {
    FutexWordType tid = current_tid();
    // Fast path: check ownership with a relaxed load first so recursive locks
    // (e.g., stdio operations inside flockfile) avoid atomic RMWs.
    FutexWordType cur = state.load(cpp::MemoryOrder::RELAXED);
    if ((cur & OWNER_MASK) == tid) {
      // Trap instead of wrapping |count| to 0, which would silently corrupt
      // lock ownership on subsequent unlocks.
      if (LIBC_UNLIKELY(count == cpp::numeric_limits<uint32_t>::max()))
        __builtin_trap();
      ++count;
      return;
    }
    if (LIBC_LIKELY(cur == UNLOCKED && state.compare_exchange_strong(
                                           cur, tid, cpp::MemoryOrder::ACQUIRE,
                                           cpp::MemoryOrder::RELAXED))) {
      count = 1;
      return;
    }
    lock_slow(tid);
  }

  [[nodiscard]] LIBC_INLINE bool try_lock() {
    FutexWordType tid = current_tid();
    FutexWordType cur = state.load(cpp::MemoryOrder::RELAXED);
    if ((cur & OWNER_MASK) == tid) {
      if (LIBC_UNLIKELY(count == cpp::numeric_limits<uint32_t>::max()))
        return false;
      ++count;
      return true;
    }
    if (cur != UNLOCKED)
      return false;
    if (!state.compare_exchange_strong(cur, tid, cpp::MemoryOrder::ACQUIRE,
                                       cpp::MemoryOrder::RELAXED))
      return false;
    count = 1;
    return true;
  }

  LIBC_INLINE void unlock() {
    FutexWordType tid = current_tid();
    FutexWordType cur = state.load(cpp::MemoryOrder::RELAXED);
    // Guard against unmatched or cross-thread unlocks without touching |count|
    // when not owned, preserving safety against data races and underflow.
    if (LIBC_UNLIKELY((cur & OWNER_MASK) != tid || count == 0))
      return;
    --count;
    if (count != 0)
      return;
    FutexWordType prev = state.exchange(UNLOCKED, cpp::MemoryOrder::RELEASE);
    if (LIBC_UNLIKELY((prev & WAITERS_BIT) != 0))
      wake();
  }
};

static_assert(sizeof(FileMutex) == 8, "FileMutex must be 8 bytes.");
static_assert(alignof(FileMutex) == 4, "FileMutex must be 4-byte aligned.");

} // namespace LIBC_NAMESPACE_DECL

#else

#include "src/__support/threads/mutex.h"
#include "src/__support/threads/mutex_common.h"

namespace LIBC_NAMESPACE_DECL {

// Fallback recursive mutex wrapping Mutex on non-Linux platforms.
class FileMutex {
  Mutex mutex;

public:
  LIBC_INLINE constexpr FileMutex()
      : mutex(/*is_priority_inherit=*/false, /*is_recursive=*/true,
              /*is_robust=*/false, /*is_pshared=*/false) {}
  FileMutex(const FileMutex &) = delete;
  FileMutex &operator=(const FileMutex &) = delete;

  LIBC_INLINE void lock() { mutex.lock(); }
  [[nodiscard]] LIBC_INLINE bool try_lock() {
    return mutex.try_lock() == MutexError::NONE;
  }
  LIBC_INLINE void unlock() { mutex.unlock(); }
};

} // namespace LIBC_NAMESPACE_DECL

#endif // LIBC_TARGET_OS_IS_LINUX

#elif LIBC_THREAD_MODE == LIBC_THREAD_MODE_SINGLE

namespace LIBC_NAMESPACE_DECL {

// Empty passthrough recursive mutex for single-threaded configurations.
class FileMutex {
public:
  LIBC_INLINE constexpr FileMutex() = default;
  FileMutex(const FileMutex &) = delete;
  FileMutex &operator=(const FileMutex &) = delete;

  LIBC_INLINE void lock() {}
  [[nodiscard]] LIBC_INLINE bool try_lock() { return true; }
  LIBC_INLINE void unlock() {}
};

} // namespace LIBC_NAMESPACE_DECL

#elif LIBC_THREAD_MODE == LIBC_THREAD_MODE_EXTERNAL

// TODO: Implement the interfacing, if necessary, e.g. "extern struct
// FileMutex;"

#endif // LIBC_THREAD_MODE == LIBC_THREAD_MODE_PLATFORM

#endif // LLVM_LIBC_SRC___SUPPORT_FILE_FILE_MUTEX_H
