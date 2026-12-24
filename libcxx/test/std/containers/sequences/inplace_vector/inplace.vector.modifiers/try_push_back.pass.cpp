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

// constexpr optional<reference> try_push_back(const T& x);
// constexpr optional<reference> try_push_back(T&& x);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <optional>
#include <ranges>
#include <utility>

#include "../common.h"
#include "copy_move_types.h"
#include "MoveOnly.h"
#include "test_macros.h"

struct TracerWithValue {
  TracedCopyMove tracer;
  int value;

  constexpr TracerWithValue() : tracer(), value(0) {}
  constexpr TracerWithValue(const TracerWithValue& other) : tracer(other.tracer), value(1) {}
  constexpr TracerWithValue(TracerWithValue&& other) : tracer(std::move(other.tracer)), value(2) {}
};

template <typename T>
constexpr bool test() {
  for (int size = 0; size <= 5; ++size) {
    { // const T&
      std::inplace_vector<T, 5> c(std::from_range, std::views::iota(0, size));
      const T value                                    = 100;
      std::same_as<std::optional<T&>> decltype(auto) r = c.try_push_back(value);

      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
      if (size < 5) {
        assert(r.has_value() && &*r == &c.back());
        assert(std::cmp_equal(c.size(), size + 1));
        assert(c[size] == 100);
      } else {
        assert(!r.has_value());
        assert(c.size() == 5);
      }
    }
    { // T&&
      std::inplace_vector<T, 5> c(std::from_range, std::views::iota(0, size));
      std::same_as<std::optional<T&>> decltype(auto) r = c.try_push_back(100);

      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
      if (size < 5) {
        assert(r.has_value() && &*r == &c.back());
        assert(std::cmp_equal(c.size(), size + 1));
        assert(c[size] == 100);
      } else {
        assert(!r.has_value());
        assert(c.size() == 5);
      }
    }
  }
  {
    std::inplace_vector<T, 0> c;
    const T value                                     = 100;
    std::same_as<std::optional<T&>> decltype(auto) r1 = c.try_push_back(value);
    std::same_as<std::optional<T&>> decltype(auto) r2 = c.try_push_back(100);
    assert(!r1.has_value() && !r2.has_value());
    assert(c.empty());
  }
  { // the argument may refer to an element of the container itself
    std::inplace_vector<T, 3> c{1, 2};
    assert(c.try_push_back(c[0]).has_value());
    assert(!c.try_push_back(c[0]).has_value());
    assert_inplace_vector_equal(c, {1, 2, 1});
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      TracerWithValue tracer{};

      std::inplace_vector<TracerWithValue, 2> c;

      std::same_as<std::optional<TracerWithValue&>> decltype(auto) r = c.try_push_back(tracer);
      assert(r.has_value());
      assert(r->tracer.constCopy == 1);
      assert(r->value == 1);

      std::same_as<std::optional<TracerWithValue&>> decltype(auto) r2 = c.try_push_back(std::move(tracer));
      assert(r2.has_value());
      assert(r2->tracer.nonConstMove == 1);
      assert(r2->value == 2);
    }
    {
      std::inplace_vector<MoveOnly, 1> c;
      auto r = c.try_push_back(MoveOnly(1));
      assert(r);
      assert(r->get() == 1);

      // when there is no effect, the argument is not moved from
      MoveOnly m(2);
      auto r2 = c.try_push_back(std::move(m));
      assert(!r2);
      assert(m.get() == 2);
      assert(c[0].get() == 1);
    }
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    const T value(1);
    auto r1 = c.try_push_back(value); // const T&
    assert(r1.has_value() && &*r1 == &c.back());
    assert(!c.try_push_back(value).has_value());
    assert_inplace_vector_equal(c, {1});
    c.clear();
    auto r2 = c.try_push_back(2); // T&&
    assert(r2.has_value() && &*r2 == &c.back());
    assert(!c.try_push_back(3).has_value());
    assert_inplace_vector_equal(c, {2});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // no initialization occurs if size() == capacity()
    std::inplace_vector<ThrowingValue, 4> c{ThrowingValue(1), ThrowingValue(2), ThrowingValue(3), ThrowingValue(4)};
    try {
      ThrowingValue value(5);
      ThrowingValue::throw_after = 0;
      assert(!c.try_push_back(value).has_value());
      assert(!c.try_push_back(std::move(value)).has_value());
      ThrowingValue::throw_after = -1;
    } catch (int) {
      assert(false);
    }
    assert_inplace_vector_equal(c, {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3), ThrowingValue(4)});
  }

  { // const T&
    const ThrowingValue value(100);
    std::inplace_vector<ThrowingValue, 5> c{ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    ThrowingValue::throw_after = 0;
    try {
      (void)c.try_push_back(value);
      assert(false);
    } catch (int) {
    }
    ThrowingValue::throw_after = -1;
    assert_inplace_vector_equal(c, {0, 1, 2, 3});
  }
  { // T&&
    ThrowingValue value(100);
    std::inplace_vector<ThrowingValue, 5> c{ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    ThrowingValue::throw_after = 0;
    try {
      (void)c.try_push_back(std::move(value));
      assert(false);
    } catch (int) {
    }
    ThrowingValue::throw_after = -1;
    assert_inplace_vector_equal(c, {0, 1, 2, 3});
  }
}
#endif

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_exceptions();
#endif

  return 0;
}
