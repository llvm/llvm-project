//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23
// REQUIRES: can-test-hardening-assertions-fast
// UNSUPPORTED: availability-stacktrace-missing

// (19.6.4.3)
// [stacktrace.basic.obs], observers
//
//   const_reference operator[](size_type frame_no) const;
//
// Hardened requirements, per P3697R1:
// https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2025/p3697r1.html#basic_stacktrace
// Specifically: "Hardened preconditions: frame_no < size() is true."

#include <stacktrace>

#include "check_assertion.h"

int main(int, char**) {
  {
    std::stacktrace const empty;
    TEST_LIBCPP_ASSERT_FAILURE(empty[0], "basic_stacktrace::operator[] index out of bounds");
  }

  {
    std::stacktrace const st = std::stacktrace::current();
    TEST_LIBCPP_ASSERT_FAILURE(st[st.size()], "basic_stacktrace::operator[] index out of bounds");
  }

  return 0;
}
