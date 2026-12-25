//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <algorithm>

// template<class InputIterator, class Predicate>
//   constexpr InputIterator find_if(InputIterator first, InputIterator last, Predicate pred); // constexpr since C++20

#include <algorithm>
#include <cassert>
#include <functional>
#include <iterator>

#include "test_macros.h"
#include "test_iterators.h"

struct EqualTo {
  int v;
  TEST_CONSTEXPR EqualTo(int val) : v(val) {}
  TEST_CONSTEXPR bool operator()(int other) const { return v == other; }
};

template <class Iter>
TEST_CONSTEXPR_CXX20 void test_iter() {
  int range[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  // We don't find what we're looking for in the range
  {
    {
      Iter result = std::find_if(Iter(range), Iter(range), EqualTo(0));
      assert(result == Iter(range));
    }
    {
      Iter result = std::find_if(Iter(range), Iter(std::end(range)), EqualTo(999));
      assert(result == Iter(std::end(range)));
    }
  }

  // Tests with sub-ranges of various sizes
  for (int size = 1; size != 10; ++size) {
    for (int i = 0; i != size - 1; ++i) {
      Iter result = std::find_if(Iter(range), Iter(range + size), EqualTo(i));
      assert(result == Iter(range + i));
    }
  }
}

struct Polymorphic {
  int v;
  TEST_CONSTEXPR_CXX20 Polymorphic(int val) : v(val) {}
  TEST_CONSTEXPR_CXX20 Polymorphic(const Polymorphic& other) : v(other.v) {}
  TEST_CONSTEXPR_CXX20 Polymorphic& operator=(const Polymorphic& other) {
    v = other.v;
    return *this;
  }
  TEST_CONSTEXPR_CXX20 virtual ~Polymorphic() {}
};

struct PolyEqualTo {
  int v;
  TEST_CONSTEXPR PolyEqualTo(int val) : v(val) {}
  TEST_CONSTEXPR bool operator()(const Polymorphic& other) const { return v == other.v; }
};

TEST_CONSTEXPR_CXX20 bool test() {
  test_iter<cpp17_input_iterator<int*> >();
  test_iter<forward_iterator<int*> >();
  test_iter<bidirectional_iterator<int*> >();
  test_iter<random_access_iterator<int*> >();

  { // Check that [nullptr, nullptr) is an accepted range
    auto result = std::find_if(static_cast<int*>(nullptr), static_cast<int*>(nullptr), [](int i) { return i == 0; });
    assert(result == nullptr);
  }
  { // Check with a polymorphic element type
    Polymorphic range[] = {Polymorphic(0), Polymorphic(1), Polymorphic(2)};
    assert(std::find_if(range, range + 3, PolyEqualTo(1)) == range + 1);
    assert(std::find_if(range, range + 3, PolyEqualTo(999)) == range + 3);
  }

  return true;
}

int main(int, char**) {
  test();
#if TEST_STD_VER >= 20
  static_assert(test());
#endif

  return 0;
}
