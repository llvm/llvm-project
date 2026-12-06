//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Minimal synchronisation and thread-lifecycle helpers for threading
/// integration tests.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TEST_INTEGRATION_SRC___SUPPORT_THREADS_THREAD_TEST_SUPPORT_H
#define LLVM_LIBC_TEST_INTEGRATION_SRC___SUPPORT_THREADS_THREAD_TEST_SUPPORT_H

#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/atomic.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/CPP/utility.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/threads/futex_utils.h"
#include "src/__support/threads/sleep.h"
#include "src/__support/threads/thread.h"
#include "src/__support/threads/thread_attributes.h"
#include "test/IntegrationTest/test.h"

namespace LIBC_NAMESPACE_DECL {
namespace testing {

// Single-use acquire/release signal between threads.
struct Event {
  cpp::Atomic<unsigned int> ready{0U};

  LIBC_INLINE void signal() { ready.store(1U, cpp::MemoryOrder::RELEASE); }

  LIBC_INLINE bool is_signaled() {
    return ready.load(cpp::MemoryOrder::ACQUIRE) != 0U;
  }

  LIBC_INLINE void wait() {
    while (!is_signaled())
      sleep_briefly();
  }
};

// Releases N worker threads simultaneously onto a contended section without
// depending on pthread_barrier_t.
struct StartGate {
  unsigned int target;
  cpp::Atomic<unsigned int> arrived{0U};
  Event go{};

  LIBC_INLINE constexpr explicit StartGate(unsigned int n) : target(n) {}

  LIBC_INLINE void arrive_and_wait() {
    arrived.fetch_add(1U, cpp::MemoryOrder::RELEASE);
    go.wait();
  }

  LIBC_INLINE void release_when_ready() {
    while (arrived.load(cpp::MemoryOrder::ACQUIRE) != target)
      sleep_briefly();
    go.signal();
  }
};

// Acquire-spins until an atomic state word reaches |expected|.
template <typename AtomicT, typename T>
LIBC_INLINE void wait_until_eq(AtomicT &atom, T expected) {
  while (atom.load(cpp::MemoryOrder::ACQUIRE) != expected)
    sleep_briefly();
}

// Delivers a real kernel FUTEX_WAKE until the kernel reports waking at least
// one thread parked in FUTEX_WAIT.  Returns false if |abort_event| is signaled
// before a parked waiter is woken.
LIBC_INLINE bool wake_parked_waiter(Futex &futex, Event &abort_event) {
  int woken = 0;
  while (woken == 0) {
    if (abort_event.is_signaled())
      return false;
    auto res = futex.notify_all();
    ASSERT_TRUE(res.has_value());
    woken = *res;
    if (woken == 0)
      sleep_briefly();
  }
  return true;
}

// Terminates the calling thread early with an integer tag encoded as a POSIX
// void * return value, unwinding its cleanup stack.
[[noreturn]] LIBC_INLINE void exit_thread_with_tag(uintptr_t tag) {
  thread_exit(ThreadReturnValue(reinterpret_cast<void *>(tag)),
              ThreadStyle::POSIX);
}

// Non-copyable, stack-resident thread wrapper that runs a capturing callable
// without heap allocation.  The callable may return void or void *, or exit
// early via exit_thread_with_tag().
template <typename Fn> class ScopedThread {
  Fn fn;
  Thread thread{};
  bool joined = false;

  static void *trampoline(void *arg) {
    auto &callable = *static_cast<Fn *>(arg);
    if constexpr (cpp::is_same_v<decltype(callable()), void>) {
      callable();
      return nullptr;
    } else {
      return callable();
    }
  }

public:
  LIBC_INLINE explicit ScopedThread(Fn f) : fn(cpp::move(f)) {
    ASSERT_EQ(thread.run(&trampoline, &fn), 0);
  }

  ScopedThread(const ScopedThread &) = delete;
  ScopedThread &operator=(const ScopedThread &) = delete;
  ScopedThread(ScopedThread &&) = delete;
  ScopedThread &operator=(ScopedThread &&) = delete;

  LIBC_INLINE void *join() {
    ASSERT_FALSE(joined);
    void *retval = nullptr;
    ASSERT_EQ(thread.join(&retval), 0);
    joined = true;
    return retval;
  }

  LIBC_INLINE ~ScopedThread() {
    if (!joined)
      join();
  }
};

template <typename Fn> ScopedThread(Fn) -> ScopedThread<Fn>;

// Runs N identical worker threads sharing a single immutable callable.
template <size_t N, typename Fn> class ThreadGroup {
  static_assert(N > 0, "ThreadGroup requires at least one thread");

  Fn fn;
  Thread threads[N]{};
  bool joined = false;

  static void *trampoline(void *arg) {
    (*static_cast<const Fn *>(arg))();
    return nullptr;
  }

public:
  LIBC_INLINE explicit ThreadGroup(Fn f) : fn(cpp::move(f)) {
    for (size_t i = 0; i < N; ++i)
      ASSERT_EQ(threads[i].run(&trampoline, &fn), 0);
  }

  ThreadGroup(const ThreadGroup &) = delete;
  ThreadGroup &operator=(const ThreadGroup &) = delete;
  ThreadGroup(ThreadGroup &&) = delete;
  ThreadGroup &operator=(ThreadGroup &&) = delete;

  LIBC_INLINE void join_all() {
    ASSERT_FALSE(joined);
    for (size_t i = 0; i < N; ++i) {
      void *retval = nullptr;
      ASSERT_EQ(threads[i].join(&retval), 0);
    }
    joined = true;
  }

  LIBC_INLINE ~ThreadGroup() {
    if (!joined)
      join_all();
  }
};

template <size_t N, typename Fn>
LIBC_INLINE ThreadGroup<N, Fn> spawn_threads(Fn fn) {
  return ThreadGroup<N, Fn>(cpp::move(fn));
}

} // namespace testing
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_TEST_INTEGRATION_SRC___SUPPORT_THREADS_THREAD_TEST_SUPPORT_H
