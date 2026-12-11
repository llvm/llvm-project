//===-- sanitizer_mem_inline.h ----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Fast inline memory copy and fill helpers for small compile-time-constant
// sizes without calling libc or __sanitizer_internal_{memcpy,memset}.
//===----------------------------------------------------------------------===//

#ifndef SANITIZER_MEM_INLINE_H
#define SANITIZER_MEM_INLINE_H

#include "sanitizer_internal_defs.h"

namespace __sanitizer {

// Preserve pointee alignment (void* degrades to align 1).
template <uptr kBytes, typename Dst, typename Src>
ALWAYS_INLINE void CopyBytesInline(Dst* __restrict dst,
                                   const Src* __restrict src) {
#if __has_builtin(__builtin_memcpy_inline)
  __builtin_memcpy_inline(dst, src, kBytes);
#else
  // GCC optimizes this constant-size loop into inline vector/rep ops.
  for (uptr i = 0; i < kBytes; ++i)
    reinterpret_cast<u8*>(dst)[i] = reinterpret_cast<const u8*>(src)[i];
#endif
}

// Preserve pointee alignment (void* degrades to align 1).
template <uptr kBytes, typename Dst>
ALWAYS_INLINE void FillBytesInline(Dst* dst, u8 val) {
#if __has_builtin(__builtin_memset_inline)
  __builtin_memset_inline(dst, val, kBytes);
#else
  // GCC optimizes this constant-size loop into inline vector/rep ops.
  for (uptr i = 0; i < kBytes; ++i) reinterpret_cast<u8*>(dst)[i] = val;
#endif
}

}  // namespace __sanitizer

#endif  // SANITIZER_MEM_INLINE_H
