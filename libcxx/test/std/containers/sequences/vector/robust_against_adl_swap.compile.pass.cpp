//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <vector>

// Validate that std::vector doesn't use ADL to swap its internal pointers. An unconstrained swap in an associated
// namespace of the element type would otherwise be ambiguous with std::swap.

#include <vector>

namespace adl {
struct S {};

template <class T>
void swap(T&, T&);
} // namespace adl

template <class T>
void test(std::vector<T> v, std::vector<T> w, T val) {
  // reallocation
  v.reserve(10);
  v.push_back(val);
  v.resize(20);
  v.shrink_to_fit();

  // swap
  v.swap(w);
}

template void test(std::vector<adl::S>, std::vector<adl::S>, adl::S);
template void test(std::vector<adl::S*>, std::vector<adl::S*>, adl::S*);
