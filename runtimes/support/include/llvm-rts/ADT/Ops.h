//===- llvm-rts/ADT/Ops.h - Customization of the rts classes ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_RTS_ADT_OPS_H
#define LLVM_RTS_ADT_OPS_H

/// The rts class templates take a type Ops with the operations that depend on
/// the consumer:
///
///   static constexpr bool checksEnabled;
///   static void check(bool cond, const char *msg);
///   static void *memCpy(void *dst, const void *src, size_t num);
///   static int memCmp(const void *lhs, const void *rhs, size_t num);
///   static size_t strLen(const char *str);
///   static void *reallocate(void *ptr, size_t oldNum, size_t newNum,
///                           size_t size);
///   static void deallocate(void *ptr);
///
/// check() handles the violated invariant that msg describes if cond is false.
/// It is only required, and cond is only evaluated, if checksEnabled is true.
///
/// memCpy(), memCmp() and strLen() are like memcpy(), memcmp() and strlen();
/// DefaultMemoryOps implements them.
///
/// reallocate() and deallocate() handle heap memory. reallocate() has the
/// semantics of reallocarray(ptr, newNum, size), except that it also receives
/// oldNum (the number of elements of size bytes previously allocated at ptr,
/// or 0 if ptr is nullptr), handles overflow and allocation failure itself,
/// and never returns nullptr. Its result is aligned to at least
/// __STDCPP_DEFAULT_NEW_ALIGNMENT__.
///
/// A class template only requires the operations that it uses.
///
/// Ops is provided by the consumer, which makes the consumer's instantiations
/// distinct from those of other runtimes. Nothing in llvm_rts may depend on a
/// consumer's configuration by other means, such as NDEBUG.

// MSVC lacks the builtins, so it uses the C library functions.
#if defined(_MSC_VER) && !defined(__clang__)
#include <string.h>
#define LLVM_RTS_BUILTIN(name) ::name
#else
#define LLVM_RTS_BUILTIN(name) __builtin_##name
#endif

namespace llvm_rts {

using size_t = decltype(sizeof(0));

/// memCpy(), memCmp() and strLen() of an Ops type, for use as its base class.
/// They may lower to calls to memcpy(), memcmp() and strlen().
struct DefaultMemoryOps {
  static void *memCpy(void *Dst, const void *Src, size_t Num) {
    return LLVM_RTS_BUILTIN(memcpy)(Dst, Src, Num);
  }
  static int memCmp(const void *LHS, const void *RHS, size_t Num) {
    return LLVM_RTS_BUILTIN(memcmp)(LHS, RHS, Num);
  }
  static size_t strLen(const char *Str) {
    return LLVM_RTS_BUILTIN(strlen)(Str);
  }
};

} // namespace llvm_rts

#undef LLVM_RTS_BUILTIN

/// Internal to the rts headers.
#define LLVM_RTS_CHECK(Ops, Cond, Msg)                                         \
  do {                                                                         \
    if constexpr (Ops::checksEnabled)                                          \
      Ops::check(Cond, Msg);                                                   \
  } while (false)

#endif // LLVM_RTS_ADT_OPS_H
