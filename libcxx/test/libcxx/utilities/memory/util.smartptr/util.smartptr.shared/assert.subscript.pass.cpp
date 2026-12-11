//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14
// REQUIRES: can-test-hardening-assertions-fast

// <memory>

#include <memory>

#include "check_assertion.h"

int main(int, char**) {
  // Keep the tested indices inside the allocation so only the shared_ptr bounds apply.
  std::shared_ptr<int[]> storage(new int[4]);
  std::shared_ptr<int[2]> bounded(storage, storage.get() + 1);
  std::shared_ptr<int[]> unbounded = bounded;

  TEST_LIBCPP_ASSERT_FAILURE(bounded[-1], "shared_ptr::operator[] index out of bounds");
  TEST_LIBCPP_ASSERT_FAILURE(bounded[2], "shared_ptr::operator[] index out of bounds");
  TEST_LIBCPP_ASSERT_FAILURE(unbounded[-1], "shared_ptr::operator[] index out of bounds");

  return 0;
}
