//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14

// <unordered_map>

// class unordered_map

// template <class H2, class P2>
//   void merge(unordered_map<key_type, value_type, H2, P2, allocator_type>& source); // constexpr since C++26
// template <class H2, class P2>
//   void merge(unordered_map<key_type, value_type, H2, P2, allocator_type>&& source); // constexpr since C++26
// template <class H2, class P2>
//   void merge(unordered_multimap<key_type, value_type, H2, P2, allocator_type>& source); // constexpr since C++26
// template <class H2, class P2>
//   void merge(unordered_multimap<key_type, value_type, H2, P2, allocator_type>&& source); // constexpr since C++26

#include <unordered_map>
#include <cassert>
#include "constexpr_hash.h"
#include "test_macros.h"
#include "Counter.h"

template <class Map>
TEST_CONSTEXPR_CXX26 bool map_equal(const Map& map, Map other) {
  return map == other;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
template <class T>
struct throw_hasher {
  bool& should_throw_;

  throw_hasher(bool& should_throw) : should_throw_(should_throw) {}

  std::size_t operator()(const T& p) const {
    if (should_throw_)
      throw 0;
    return std::hash<T>()(p);
  }
};
#endif

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  {
    std::unordered_map<int, int, Hash<int>> src{{1, 0}, {3, 0}, {5, 0}};
    std::unordered_map<int, int, Hash<int>> dst{{2, 0}, {4, 0}, {5, 0}};
    dst.merge(src);
    assert(map_equal(src, {{5, 0}}));
    assert(map_equal(dst, {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}}));
  }

#ifndef TEST_HAS_NO_EXCEPTIONS

  if (!TEST_IS_CONSTANT_EVALUATED) {
    bool do_throw = false;
    typedef std::unordered_map<Counter<int>, int, throw_hasher<Counter<int>>> map_type;
    map_type src({{1, 0}, {3, 0}, {5, 0}}, 0, throw_hasher<Counter<int>>(do_throw));
    map_type dst({{2, 0}, {4, 0}, {5, 0}}, 0, throw_hasher<Counter<int>>(do_throw));

    assert(Counter_base::gConstructed == 6);

    do_throw = true;
    try {
      dst.merge(src);
    } catch (int) {
      do_throw = false;
    }
    assert(!do_throw);
    assert(map_equal(src, map_type({{1, 0}, {3, 0}, {5, 0}}, 0, throw_hasher<Counter<int>>(do_throw))));
    assert(map_equal(dst, map_type({{2, 0}, {4, 0}, {5, 0}}, 0, throw_hasher<Counter<int>>(do_throw))));
  }
#endif
  if (!TEST_IS_CONSTANT_EVALUATED)
    assert(Counter_base::gConstructed == 0);
  struct equal {
    equal() = default;

    bool operator()(const Counter<int>& lhs, const Counter<int>& rhs) const { return lhs == rhs; }
  };
  struct hasher {
    hasher() = default;
    std::size_t operator()(const Counter<int>& p) const { return std::hash<Counter<int>>()(p); }
  };
  {
    typedef std::unordered_map<Counter<int>, int, std::hash<Counter<int>>, std::equal_to<Counter<int>>> first_map_type;
    typedef std::unordered_map<Counter<int>, int, hasher, equal> second_map_type;
    typedef std::unordered_multimap<Counter<int>, int, hasher, equal> third_map_type;

    if (!TEST_IS_CONSTANT_EVALUATED) {
      first_map_type first{{1, 0}, {2, 0}, {3, 0}};
      second_map_type second{{2, 0}, {3, 0}, {4, 0}};
      third_map_type third{{1, 0}, {3, 0}};

      assert(Counter_base::gConstructed == 8);

      first.merge(second);
      first.merge(third);

      assert(map_equal(first, {{1, 0}, {2, 0}, {3, 0}, {4, 0}}));
      assert(map_equal(second, {{2, 0}, {3, 0}}));
      assert(map_equal(third, {{1, 0}, {3, 0}}));

      assert(Counter_base::gConstructed == 8);
    }
    if (!TEST_IS_CONSTANT_EVALUATED)
      assert(Counter_base::gConstructed == 0);
    if (!TEST_IS_CONSTANT_EVALUATED) {
      first_map_type first{{1, 0}, {2, 0}, {3, 0}};
      second_map_type second{{2, 0}, {3, 0}, {4, 0}};
      third_map_type third{{1, 0}, {3, 0}};

      assert(Counter_base::gConstructed == 8);

      first.merge(std::move(second));
      first.merge(std::move(third));

      assert(map_equal(first, {{1, 0}, {2, 0}, {3, 0}, {4, 0}}));
      assert(map_equal(second, {{2, 0}, {3, 0}}));
      assert(map_equal(third, {{1, 0}, {3, 0}}));

      assert(Counter_base::gConstructed == 8);
    }
    if (!TEST_IS_CONSTANT_EVALUATED)
      assert(Counter_base::gConstructed == 0);
  }
  {
    std::unordered_map<int, int, Hash<int> > first;
    {
      std::unordered_map<int, int, Hash<int> > second;
      first.merge(second);
      first.merge(std::move(second));
    }
    if (!TEST_IS_CONSTANT_EVALUATED) {
      std::unordered_multimap<int, int, Hash<int> > second;
      first.merge(second);
      first.merge(std::move(second));
    }
  }
  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test<support::constexpr_hash>());
#endif
  test();
  return 0;
}
