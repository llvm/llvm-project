//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TEST_STD_CONTAINERS_SEQUENCES_INPLACE_VECTOR_COMMON_H
#define TEST_STD_CONTAINERS_SEQUENCES_INPLACE_VECTOR_COMMON_H

#include <algorithm>
#include <cassert>
#include <compare>
#include <cstddef>
#include <iterator>
#include <inplace_vector>
#include <initializer_list>
#include <new>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <string>
#include <memory>

#include "test_macros.h"

// Using inplace_vector<T, N> with a non-trivial T (or N > 0 and a T that is not trivially default
// constructible) in constant expressions requires compiler support for P3074R7 (trivial unions).
// Clang: https://github.com/llvm/llvm-project/pull/185886 and
//        https://github.com/llvm/llvm-project/pull/252384
#ifdef __cpp_trivial_union
#  define TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR 1
#else
#  define TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR 0
#endif

template <class T>
using InplaceVector32 = std::inplace_vector<T, 32>;

template <class C, typename R = std::initializer_list<std::ranges::range_value_t<C>>>
  requires std::ranges::range<R>
constexpr void assert_inplace_vector_equal(const C& c, R&& expected) {
  assert(std::cmp_equal(c.size(), std::ranges::distance(expected)));
  assert(std::ranges::equal(c, expected));
}

// Overload to allow the following convenient shorthand: assert_inplace_vector_equal(vec, {1,2,3,4,5})
template <class C>
  requires(!std::is_convertible_v<int, std::ranges::range_value_t<C>>)
constexpr void assert_inplace_vector_equal(const C& c, std::initializer_list<int> expected) {
  assert(c.size() == expected.size());
  auto it = expected.begin();
  for (const auto& elem : c)
    assert(elem == *it++);
}

class Stringy {
  std::string str_;

public:
  constexpr Stringy(int n = 0) : str_(n + 100, 'a') {}

  constexpr Stringy(const Stringy&)                       = default;
  constexpr Stringy(Stringy&&)                            = default;
  constexpr Stringy& operator=(const Stringy&)            = default;
  friend bool operator==(const Stringy&, const Stringy&)  = default;
  friend auto operator<=>(const Stringy&, const Stringy&) = default;
};

class AllocatingType {
  std::shared_ptr<int> p_;

public:
  constexpr AllocatingType(int n = 0) : p_(std::make_shared<int>(n)) {}
  constexpr AllocatingType(const AllocatingType& r) : p_(r.p_) {}
  constexpr AllocatingType(AllocatingType&& r) : p_(std::move(r.p_)) {}
  constexpr AllocatingType& operator=(const AllocatingType& r) {
    p_ = r.p_;
    return *this;
  }
  friend bool operator==(const AllocatingType& l, const AllocatingType& r) { return *l.p_ == *r.p_; }
  friend auto operator<=>(const AllocatingType& l, const AllocatingType& r) { return *l.p_ <=> *r.p_; }
};

#ifndef TEST_HAS_NO_EXCEPTIONS
struct ThrowingValue {
  inline static int alive = 0;
  // Throw once this many operations (of any kind) have succeeded. Never throw if negative.
  inline static int throw_after = -1;
  // Same, but only counting constructions from an int. This allows checking that an operation has no effects when
  // constructing an element throws, which isn't guaranteed when copying or moving an element throws.
  inline static int throw_after_conversions = -1;

  int value = 0;

  static void reset() {
    alive                   = 0;
    throw_after             = -1;
    throw_after_conversions = -1;
  }

  static void maybe_throw(int& counter = throw_after) {
    if (counter == 0)
      throw 1;
    if (counter > 0)
      --counter;
  }

  ThrowingValue() {
    maybe_throw();
    ++alive;
  }

  ThrowingValue(int v) : value(v) {
    maybe_throw();
    maybe_throw(throw_after_conversions);
    ++alive;
  }

  ThrowingValue(const ThrowingValue& other) : value(other.value) {
    maybe_throw();
    ++alive;
  }

  ThrowingValue(ThrowingValue&& other) : value(other.value) {
    maybe_throw();
    ++alive;
  }

  ThrowingValue& operator=(const ThrowingValue& other) {
    maybe_throw();
    value = other.value;
    return *this;
  }

  ThrowingValue& operator=(ThrowingValue&& other) {
    maybe_throw();
    value = other.value;
    return *this;
  }

  ~ThrowingValue() { --alive; }

  friend bool operator==(const ThrowingValue& lhs, const ThrowingValue& rhs) { return lhs.value == rhs.value; }
  friend bool operator==(const ThrowingValue& lhs, int rhs) { return lhs.value == rhs; }
};

// A utility helper to test every point a value can throw at during an operation which can have a constructor throw.
// E.g. During the new object construction, or during moving in cases where the inplace_vector's items need to be
// moved around.
//
// make() returns an inplace_vector configured however we want.
// op(...) would run the function we want to test, e.g. emplace(...), resize(...)
// on_throw(...) asserts the invariant that should hold, e.g. for the strong exception safety guarantee we want to verify
// that the inplace_vector is unchanged.
//
// Example:
// We want to test std::inplace_vector<ThrowingValue, 5>::resize()
// make = []{ return std::inplace_vector<ThrowingValue, 5>{...}; }
// op = [&](auto&& c){ c.resize(5); }
// on_throw = [&](auto&& c, n) { <verify that [0..n) is unchanged> }
// n will run from 0, 1, 2, 3, 4, 5 and throw when constructed at the 0th, 1st, 2nd, 3rd, 4th and 5th positions.
template <class Make, class Op, class OnThrow>
void for_each_throw_point(Make make, Op op, OnThrow on_throw) {
  for (int n = 0;; ++n) {
    const int alive_before = ThrowingValue::alive;
    bool threw             = false;
    {
      auto x                     = make();
      ThrowingValue::throw_after = n;
      try {
        op(x);
      } catch (int) {
        threw                      = true;
        ThrowingValue::throw_after = -1;
        on_throw(x, n);
      }
      ThrowingValue::throw_after = -1;
    }
    assert(ThrowingValue::alive == alive_before); // nothing leaked or destroyed twice
    // The loop terminates naturally because ThrowingValue::throw_after will be large enough that it can
    // only throw at a point that's greater than the inplace_vector's capacity, which can't be reached.
    if (!threw)
      return;
  }
}

template <class T, class IterCat>
struct throwing_iterator {
  using iterator_category = IterCat;
  using difference_type   = std::ptrdiff_t;
  using value_type        = T;
  using reference         = T&;
  using pointer           = T*;

  int i_;
  T* ptr_;

  throwing_iterator() : i_(0), ptr_(nullptr) {}

  throwing_iterator(T* ptr, int i = 0) : i_(i), ptr_(ptr) {}

  reference operator*() const {
    if (i_ == 1)
      throw 1;
    return *ptr_;
  }

  friend bool operator==(const throwing_iterator& lhs, const throwing_iterator& rhs) { return lhs.i_ == rhs.i_; }
  friend bool operator!=(const throwing_iterator& lhs, const throwing_iterator& rhs) { return !(lhs == rhs); }

  throwing_iterator& operator++() {
    ++i_;
    ++ptr_;
    return *this;
  }

  throwing_iterator operator++(int) {
    auto tmp = *this;
    ++*this;
    return tmp;
  }
};

template <class Func>
void assert_throws_bad_alloc(Func func) {
  try {
    func();
    assert(false);
  } catch (const std::bad_alloc&) {
  }
}
#endif

// A non-trivial element type that counts live objects through a caller-owned counter, so that it
// remains usable in constant expressions (unlike the static counters of e.g. archetypes.h).
struct AliveTracker {
  int* alive_;
  int value;

  constexpr AliveTracker(int& alive, int v) : alive_(&alive), value(v) { ++*alive_; }
  constexpr AliveTracker(const AliveTracker& other) : alive_(other.alive_), value(other.value) { ++*alive_; }
  constexpr AliveTracker(AliveTracker&& other) : alive_(other.alive_), value(other.value) {
    other.value = -1;
    ++*alive_;
  }
  constexpr AliveTracker& operator=(const AliveTracker& other) {
    value = other.value;
    return *this;
  }
  constexpr AliveTracker& operator=(AliveTracker&& other) {
    value       = other.value;
    other.value = -1;
    return *this;
  }
  constexpr ~AliveTracker() { --*alive_; }

  friend constexpr bool operator==(const AliveTracker& x, const AliveTracker& y) { return x.value == y.value; }
  friend constexpr bool operator==(const AliveTracker& x, int y) { return x.value == y; }
};

class TrackDestroys {
public:
  static inline size_t destroyed = 0;

  TrackDestroys()                                = default;
  TrackDestroys(const TrackDestroys&)            = default;
  TrackDestroys& operator=(const TrackDestroys&) = default;
  static void reset() { destroyed = 0; }

  ~TrackDestroys() { destroyed++; }

  friend bool operator==(const TrackDestroys&, const TrackDestroys&) = default;
};

struct Tracker {
  int copy_assignments = 0;
  int move_assignments = 0;
};

struct TrackedAssignment {
  Tracker* tracker_;
  TEST_CONSTEXPR_CXX14 explicit TrackedAssignment(Tracker* tracker) : tracker_(tracker) {}

  TrackedAssignment(TrackedAssignment const&) = default;
  TrackedAssignment(TrackedAssignment&&)      = default;

  TEST_CONSTEXPR_CXX14 TrackedAssignment& operator=(TrackedAssignment const&) {
    tracker_->copy_assignments++;
    return *this;
  }
  TEST_CONSTEXPR_CXX14 TrackedAssignment& operator=(TrackedAssignment&&) {
    tracker_->move_assignments++;
    return *this;
  }
};

#endif // TEST_STD_CONTAINERS_SEQUENCES_INPLACE_VECTOR_COMMON_H
