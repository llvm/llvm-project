//===- TestUtils.h - Shared helpers for the rts tests -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_RTS_UNITTESTS_TESTUTILS_H
#define LLVM_RTS_UNITTESTS_TESTUTILS_H

#include "llvm-rts/ADT/Ops.h"
#include <cstdlib>

// Has no check().
struct UncheckedTestOps : llvm_rts::DefaultMemoryOps {
  static constexpr bool checksEnabled = false;
  static void *reallocate(void *ptr, size_t /*oldNum*/, size_t newNum,
                          size_t size) {
    void *res = realloc(ptr, newNum * size);
    if (!res)
      abort();
    return res;
  }
  static void deallocate(void *ptr) { free(ptr); }
};

struct TestOps : UncheckedTestOps {
  static constexpr bool checksEnabled = true;
  static void check(bool cond, const char *) {
    if (!cond)
      abort();
  }
};

#endif // LLVM_RTS_UNITTESTS_TESTUTILS_H
