//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14, c++17

// <memory>

// template <class T>
//   constexpr void destroy_at(T* location);
//
// namespace ranges {
//   template<destructible T>
//     constexpr void destroy_at(T* location) noexcept;
// }
//
// LWG3889: If T is an array type, the elements are destroyed in decreasing index order.

#include <cassert>
#include <memory>

#include "test_macros.h"

struct DestructionLog {
  int ids[6] = {};
  int size   = 0;
};

struct Tracked {
  int id;
  DestructionLog* log;

  constexpr ~Tracked() { log->ids[log->size++] = id; }
};

// Holds an array without destroying it, so that the test can end its lifetime with destroy_at.
template <class T>
union Storage {
  T value;

  constexpr ~Storage() {}
};

template <class DestroyAt>
constexpr void test(DestroyAt destroy_at) {
  {
    DestructionLog log;
    Storage<Tracked[3]> storage{{{0, &log}, {1, &log}, {2, &log}}};
    destroy_at(&storage.value);
    assert(log.size == 3);
    assert(log.ids[0] == 2);
    assert(log.ids[1] == 1);
    assert(log.ids[2] == 0);
  }
  {
    DestructionLog log;
    Storage<Tracked[3][2]> storage{{{{0, &log}, {1, &log}}, {{2, &log}, {3, &log}}, {{4, &log}, {5, &log}}}};
    destroy_at(&storage.value);
    assert(log.size == 6);
    for (int i = 0; i != 6; ++i)
      assert(log.ids[i] == 5 - i);
  }
}

constexpr bool test() {
  test([](auto* p) { std::destroy_at(p); });
  test([](auto* p) { std::ranges::destroy_at(p); });

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
