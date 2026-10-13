//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++11
// UNSUPPORTED: no-threads
// REQUIRES: linux || windows

// Check the flag before and after the first heavy fence, including concurrent first calls on Linux.

#include <__atomic/asymmetric_thread_fence.h>
#include <atomic>
#include <cassert>
#include <thread>
#include <vector>

#include "make_test_thread.h"

#if defined(__linux__)
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

#if !_LIBCPP_HAS_GUARANTEED_ASYMMETRIC_THREAD_FENCE
static bool can_use_private_expedited_membarrier() {
#  if defined(__linux__) && defined(SYS_membarrier)
  constexpr int private_expedited          = 1 << 3;
  constexpr int register_private_expedited = 1 << 4;

  long commands = syscall(SYS_membarrier, /* MEMBARRIER_CMD_QUERY */ 0, 0, 0);
  return commands != -1 && (commands & private_expedited) != 0 &&
         syscall(SYS_membarrier, register_private_expedited, 0, 0) == 0 &&
         syscall(SYS_membarrier, private_expedited, 0, 0) == 0;
#  else
  return false;
#  endif
}
#endif

int main(int, char**) {
#if _LIBCPP_HAS_GUARANTEED_ASYMMETRIC_THREAD_FENCE
  assert(std::__asymmetric_thread_fence_is_asymmetric.load());
  std::__asymmetric_thread_fence_heavy(std::memory_order_seq_cst);
  assert(std::__asymmetric_thread_fence_is_asymmetric.load());
#else
  assert(!std::__asymmetric_thread_fence_is_asymmetric.load());
  std::__asymmetric_thread_fence_light(std::memory_order_seq_cst);
  assert(!std::__asymmetric_thread_fence_is_asymmetric.load());

  // The very first heavy fence comes from 8 threads at once.
  std::atomic<bool> go(false);
  std::vector<std::thread> threads;
  for (int i = 0; i != 8; ++i)
    threads.push_back(support::make_test_thread([&go] {
      while (!go.load())
        std::this_thread::yield();
      std::__asymmetric_thread_fence_heavy(std::memory_order_seq_cst);
      std::__asymmetric_thread_fence_light(std::memory_order_seq_cst);
    }));
  go.store(true);
  for (std::thread& t : threads)
    t.join();

  const bool expected = can_use_private_expedited_membarrier();
  assert(std::__asymmetric_thread_fence_is_asymmetric.load() == expected);
  std::__asymmetric_thread_fence_heavy(std::memory_order_seq_cst);
  assert(std::__asymmetric_thread_fence_is_asymmetric.load() == expected);
#endif
  return 0;
}
