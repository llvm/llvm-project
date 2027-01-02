// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// These internal fences follow P1202. A heavy fence pairs with either kind of fence as if both were
// seq_cst thread fences. Two light fences provide no ordering guarantee. Both helpers treat every
// memory_order as seq_cst.
//
// The library owns the heavy fence and an atomic<bool> flag shared by the inline light fences. A true
// flag means the heavy fence provides a process-wide barrier, so the light fence can use a compiler
// barrier. Otherwise, both use a full thread fence.
//
// All supported Windows targets provide FlushProcessWriteBuffers, so the header selects a compiler
// barrier at compile time without loading the flag. On Linux, the first heavy fence checks for
// membarrier's PRIVATE_EXPEDITED command at runtime. The flag becomes true only after registration
// and a successful process-wide barrier. Once set, the flag stays true and every heavy call must
// provide a process-wide barrier.
//
// On Linux, delaying the first heavy fence can be costly in workloads with frequent light fences.
// Each light fence before enablement executes a full seq_cst thread fence. A heavy fence during
// setup can enable the fast path before those calls begin.
//
// On macOS and other platforms without a process-wide barrier, the flag stays false. Apple's vendor
// availability annotations also disable both helpers on deployment targets without the LLVM 24 symbols.

#ifndef _LIBCPP___ATOMIC_ASYMMETRIC_THREAD_FENCE_H
#define _LIBCPP___ATOMIC_ASYMMETRIC_THREAD_FENCE_H

#include <__atomic/atomic.h>
#include <__atomic/fence.h>
#include <__atomic/memory_order.h>
#include <__config>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

#if !defined(_LIBCPP_CXX03_LANG) && _LIBCPP_HAS_THREADS

_LIBCPP_BEGIN_NAMESPACE_STD

_LIBCPP_BEGIN_EXPLICIT_ABI_ANNOTATIONS
extern _LIBCPP_AVAILABILITY_ASYMMETRIC_THREAD_FENCE _LIBCPP_EXPORTED_FROM_ABI atomic<bool>
    __asymmetric_thread_fence_is_asymmetric;
_LIBCPP_AVAILABILITY_ASYMMETRIC_THREAD_FENCE
_LIBCPP_EXPORTED_FROM_ABI void __asymmetric_thread_fence_heavy_impl(memory_order) noexcept;
_LIBCPP_END_EXPLICIT_ABI_ANNOTATIONS

_LIBCPP_AVAILABILITY_ASYMMETRIC_THREAD_FENCE inline void
__asymmetric_thread_fence_light([[__maybe_unused__]] memory_order __order) noexcept {
#  if _LIBCPP_HAS_GUARANTEED_ASYMMETRIC_THREAD_FENCE
  std::atomic_signal_fence(memory_order_seq_cst);
#  else
  if (__asymmetric_thread_fence_is_asymmetric.load(memory_order_relaxed))
    std::atomic_signal_fence(memory_order_seq_cst);
  else
    std::atomic_thread_fence(memory_order_seq_cst);
#  endif
}

_LIBCPP_AVAILABILITY_ASYMMETRIC_THREAD_FENCE inline void
__asymmetric_thread_fence_heavy(memory_order __order) noexcept {
  std::__asymmetric_thread_fence_heavy_impl(__order);
}

_LIBCPP_END_NAMESPACE_STD

#endif // !defined(_LIBCPP_CXX03_LANG) && _LIBCPP_HAS_THREADS

#endif // _LIBCPP___ATOMIC_ASYMMETRIC_THREAD_FENCE_H
