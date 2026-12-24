//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26
// UNSUPPORTED: libcpp-has-no-experimental-inplace-vector

// <inplace_vector>

// constexpr inplace_vector() noexcept;

#include <cassert>
#include <inplace_vector>

constinit std::inplace_vector<int, 1> v1;
constinit std::inplace_vector<int, 4> v;

int main(int, char**) {
  assert(v1.empty());
  assert(v.empty());

  return 0;
}
