//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <__atomic/asymmetric_thread_fence.h>
#include <__atomic/fence.h>
#include <__atomic/memory_order.h>
#include <__config>
#include <__verbose_abort>

#if defined(__linux__)
#  include <cerrno>
#  include <sys/syscall.h>
#  include <unistd.h>
#elif defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  define VC_EXTRA_LEAN
#  include <windows.h>
#endif

_LIBCPP_BEGIN_NAMESPACE_STD
_LIBCPP_BEGIN_EXPLICIT_ABI_ANNOTATIONS

#if _LIBCPP_HAS_GUARANTEED_ASYMMETRIC_THREAD_FENCE
constinit atomic<bool> __asymmetric_thread_fence_is_asymmetric{true};
#else
constinit atomic<bool> __asymmetric_thread_fence_is_asymmetric{false};
#endif

#if defined(__linux__)

namespace {

#  if defined(SYS_membarrier)
// Use the membarrier(2) ABI values directly to support builds with older kernel headers.
constexpr int __membarrier_cmd_query                      = 0;
constexpr int __membarrier_cmd_private_expedited          = 1 << 3;
constexpr int __membarrier_cmd_register_private_expedited = 1 << 4;

long __membarrier(int __cmd) noexcept { return ::syscall(SYS_membarrier, __cmd, 0, 0); }

bool __enable_membarrier() noexcept {
  long __commands = __membarrier(__membarrier_cmd_query);
  return __commands != -1 && (__commands & __membarrier_cmd_private_expedited) != 0 &&
         __membarrier(__membarrier_cmd_register_private_expedited) == 0 &&
         __membarrier(__membarrier_cmd_private_expedited) == 0;
}
#  else
bool __enable_membarrier() noexcept { return false; }
#  endif

} // namespace

void __asymmetric_thread_fence_heavy_impl([[maybe_unused]] memory_order __order) noexcept {
  bool __performed_barrier       = false;
  static const bool __asymmetric = [&__performed_barrier] {
    __performed_barrier = __enable_membarrier();
    if (__performed_barrier)
      __asymmetric_thread_fence_is_asymmetric.store(true, memory_order_relaxed);
    return __performed_barrier;
  }();
  if (!__asymmetric) {
    std::atomic_thread_fence(memory_order_seq_cst);
    return;
  }
#  if defined(SYS_membarrier)
  if (__performed_barrier || __membarrier(__membarrier_cmd_private_expedited) == 0)
    return;
#  endif
  // Light fences may already rely on a process-wide barrier.
  __libcpp_verbose_abort("membarrier(2) failed after the asymmetric thread fence was enabled: errno %d\n", errno);
}

#else

void __asymmetric_thread_fence_heavy_impl([[maybe_unused]] memory_order __order) noexcept {
#  if defined(_WIN32)
  ::FlushProcessWriteBuffers();
#  else
  // TODO: Add process-wide barriers on more platforms.
  std::atomic_thread_fence(memory_order_seq_cst);
#  endif
}

#endif

_LIBCPP_END_EXPLICIT_ABI_ANNOTATIONS
_LIBCPP_END_NAMESPACE_STD
