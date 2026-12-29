//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <unordered_map>

// template <class Key, class T, class Hash, class Pred, class Alloc>
// bool
// operator==(const unordered_map<Key, T, Hash, Pred, Alloc>& x,
//            const unordered_map<Key, T, Hash, Pred, Alloc>& y); // constexpr since C++26
//
// template <class Key, class T, class Hash, class Pred, class Alloc>
// bool
// operator!=(const unordered_map<Key, T, Hash, Pred, Alloc>& x,
//            const unordered_map<Key, T, Hash, Pred, Alloc>& y); // constexpr since C++26

// Implements paper: http://wg21.link/p0809

#include <unordered_map>
#include <cstddef>
#include <limits>
#include <cassert>
#include <functional>

#include "test_macros.h"

template <class T>
TEST_CONSTEXPR_CXX26 std::size_t hash_identity(T val) {
  return val;
}
template <class T>
TEST_CONSTEXPR_CXX26 std::size_t hash_neg(T val) {
  return std::numeric_limits<T>::max() - val;
}
template <class T>
TEST_CONSTEXPR_CXX26 std::size_t hash_scale(T val) {
  return static_cast<std::size_t>(val << 1);
}
template <class T>
TEST_CONSTEXPR_CXX26 std::size_t hash_even(T val) {
  return val & 1 ? 1 : 0;
}
template <class T>
TEST_CONSTEXPR_CXX26 std::size_t hash_same(T /*val*/) {
  return 1;
}

template <class T>
TEST_CONSTEXPR_CXX26 std::size_t hash_identity(T* val) {
  return *val;
}
template <class T>
TEST_CONSTEXPR_CXX26 std::size_t hash_neg(T* val) {
  return std::numeric_limits<T>::max() - *val;
}
template <class T>
TEST_CONSTEXPR_CXX26 std::size_t hash_scale(T* val) {
  return static_cast<std::size_t>(*val << 1);
}
template <class T>
TEST_CONSTEXPR_CXX26 std::size_t hash_even(T* val) {
  return *val & 1 ? 1 : 0;
}

template <class Map, class Ittr>
TEST_CONSTEXPR_CXX26 void populate(Map& m, Ittr start, Ittr end) {
  for (auto *p1 = start, *p2 = end; p1 != end; ++p1, --p2) {
    m.insert(std::make_pair(*p1, *(p2 - 1)));
  }
}

template <class T, std::size_t N>
TEST_CONSTEXPR_CXX26 void test(T (&vals)[N]) {
  using Hash = std::size_t (*)(T);
  using C    = std::unordered_map<T, T, Hash, std::equal_to<T> >;

  C c1(0, hash_identity);
  C c2(0, hash_neg);
  C c3(0, hash_scale);
  C c4(0, hash_even);
  C c5(0, hash_same);

  populate(c1, std::begin(vals), std::end(vals));
  populate(c2, std::begin(vals), std::end(vals));
  populate(c3, std::begin(vals), std::end(vals));
  populate(c4, std::begin(vals), std::end(vals));
  populate(c5, std::begin(vals), std::end(vals));

  assert(c1 == c1);
  assert(c1 == c2);
  assert(c1 == c3);
  assert(c1 == c4);
  assert(c1 == c5);

  assert(c2 == c1);
  assert(c2 == c2);
  assert(c2 == c3);
  assert(c2 == c4);
  assert(c2 == c5);

  assert(c3 == c1);
  assert(c3 == c2);
  assert(c3 == c3);
  assert(c3 == c4);
  assert(c3 == c5);

  assert(c4 == c1);
  assert(c4 == c2);
  assert(c4 == c3);
  assert(c4 == c4);
  assert(c4 == c5);

  assert(c5 == c1);
  assert(c5 == c2);
  assert(c5 == c3);
  assert(c5 == c4);
  assert(c5 == c5);
}

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  {
    std::size_t vals[] = {
        // clang-format off
        1,
        2, 2,
        3, 3, 3,
        4, 4, 4, 4,
        5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6,
        7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8,
        9, 9, 9, 9, 9, 9, 9, 9, 9,
        10
        // clang-format on
    };
    test(vals);
  }

  {
    bool vals[] = {true, false};
    test(vals);
  }

#ifndef TEST_IS_CONSTANT_EVALUATED
  {
    char* vals[] = {(char*)("a"), (char*)("b"), (char*)("cde")};
    test(vals);
  }
#endif

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test());
#endif
  test();
  return 0;
}
