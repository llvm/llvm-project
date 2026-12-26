//===-- lib/runtime/array.h -------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FLANG_RT_RUNTIME_ARRAY_H_
#define FLANG_RT_RUNTIME_ARRAY_H_

#include "llvm-rts/ADT/Ops.h"
#include "llvm-rts/ADT/SmallVector.h"
#include "flang-rt/runtime/memory.h"
#include "flang-rt/runtime/terminator.h"
#include <cstdint>

namespace Fortran::runtime {
// Checks, memory operations and heap memory for rts classes.
struct RtsOps : llvm_rts::DefaultMemoryOps {
  static constexpr bool checksEnabled{true};
  static void check(bool ok, const char *message) {
    if (!ok) {
      Terminator{__FILE__, __LINE__}.Crash("%s", message);
    }
  }
  static void *reallocate(
      void *ptr, std::size_t oldNum, std::size_t newNum, std::size_t size) {
    Terminator terminator{__FILE__, __LINE__};
    RUNTIME_CHECK(terminator,
        !size || (oldNum <= SIZE_MAX / size && newNum <= SIZE_MAX / size));
    return ReallocateMemoryOrCrash(
        terminator, ptr, oldNum * size, newNum * size);
  }
  static void deallocate(void *ptr) { FreeMemory(ptr); }
};

// A dynamic array that avoids std::vector.
template <typename T> using DynamicArray = llvm_rts::SmallVector<T, 4, RtsOps>;
} // namespace Fortran::runtime

#endif // FLANG_RT_RUNTIME_ARRAY_H_
