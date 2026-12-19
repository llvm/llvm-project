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
#include <utility>

#include "copy_move_types.h"
#include "MoveOnly.h"
#include "test_macros.h"

#include "../common.h"

struct TracerWithValue {
  TracedCopyMove tracer;
  int value;

  constexpr TracerWithValue() : tracer(), value(0) {}
  constexpr TracerWithValue(const TracerWithValue& other) : tracer(other.tracer), value(1) {}
  constexpr TracerWithValue(TracerWithValue&& other) : tracer(std::move(other.tracer)), value(2) {}
};

constexpr bool test() {
  {
    std::inplace_vector<unsigned int, 10> c;

    for (unsigned i = 0; i < c.capacity(); i++) {
      unsigned ii                                                 = i;
      std::same_as<std::optional<unsigned int&>> decltype(auto) v = c.try_push_back(ii);
      assert(v.has_value());
      assert(&(*v) == &c.back());
      assert(v.value() == i);
    }

    assert_inplace_vector_equal(c, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

    auto opt = c.try_push_back(10);
    assert(!opt.has_value());
    assert_inplace_vector_equal(c, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      std::inplace_vector<TrivialMoveOnly, 10> c{};

      for (int i = 0; i < static_cast<int>(c.capacity()); i++) {
        TrivialMoveOnly thing(static_cast<int>(i));
        std::same_as<std::optional<TrivialMoveOnly&>> decltype(auto) v = c.try_push_back(std::move(thing));
        assert(v.has_value());
        assert(v->get() == i);
      }
      assert_inplace_vector_equal(c, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

      TrivialMoveOnly thing2{10};
      auto opt = c.try_push_back(std::move(thing2));
      assert(!opt.has_value());
      assert_inplace_vector_equal(c, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    }

    { // push_back
      TracerWithValue tracer{};

      std::inplace_vector<TracerWithValue, 2> c;

      // const T& overload
      std::same_as<std::optional<TracerWithValue&>> decltype(auto) r = c.try_push_back(tracer);
      assert(r.has_value());
      assert(r->tracer.constCopy == 1);
      assert(r->value == 1);

      // T&& overload
      std::same_as<std::optional<TracerWithValue&>> decltype(auto) r2 = c.try_push_back(std::move(tracer));
      assert(r2.has_value());
      assert(r2->tracer.nonConstMove == 1);
      assert(r2->value == 2);

      std::same_as<std::optional<TracerWithValue&>> decltype(auto) r3 = c.try_push_back(tracer);
      assert(!r3.has_value());

      std::same_as<std::optional<TracerWithValue&>> decltype(auto) r4 = c.try_push_back(std::move(tracer));
      assert(!r4.has_value());
    }

    {
      std::inplace_vector<MoveOnly, 1> c;
      auto r = c.try_push_back(MoveOnly(1));
      assert(r);
      assert(r->get() == 1);

      auto r2 = c.try_push_back(MoveOnly(2));
      assert(!r2);
      assert(c[0].get() == 1);

      // when there is no effect, the argument is not moved from
      MoveOnly m(2);
      auto r3 = c.try_push_back(std::move(m));
      assert(!r3);
      assert(m.get() == 2);
      assert(c[0].get() == 1);
    }
  }

  return true;
}

int main(int, char**) {
  assert(test());
  static_assert(test());

#ifndef TEST_HAS_NO_EXCEPTIONS
  ThrowingValue::reset();
  {
    std::inplace_vector<ThrowingValue, 4> c{ThrowingValue(1)};

    ThrowingValue::throw_after = 0;
    try {
      (void)c.try_push_back(ThrowingValue(2));
      assert(false);
    } catch (int) {
      ThrowingValue::reset();
      assert_inplace_vector_equal(c, {ThrowingValue(1)});
    }

    try {
      ThrowingValue val(2);
      ThrowingValue::throw_after = 0;
      (void)c.try_emplace_back(std::move(val));
      assert(false);
    } catch (int) {
      ThrowingValue::reset();
      assert_inplace_vector_equal(c, {ThrowingValue(1)});
    }
  }
  { // no initialization occurs if size() == capacity()
    std::inplace_vector<ThrowingValue, 4> c{ThrowingValue(1), ThrowingValue(2), ThrowingValue(3), ThrowingValue(4)};
    try {
      ThrowingValue val(5);
      ThrowingValue::throw_after = 0;

      auto r  = c.try_push_back(val);
      auto r2 = c.try_push_back(std::move(val));
      assert(!r);
      assert(!r2);
      ThrowingValue::throw_after = -1;

      assert_inplace_vector_equal(c, {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3), ThrowingValue(4)});
    } catch (int) {
      assert(false);
    }
  }
#endif

  return 0;
}
