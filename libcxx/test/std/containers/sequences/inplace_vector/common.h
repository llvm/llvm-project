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
#include <cstddef>
#include <iterator>
#include <inplace_vector>
#include <initializer_list>
#include <new>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <utility>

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

template <class T>
using SmallInplaceVector = std::inplace_vector<T, 8>;

template <class C, typename R = std::initializer_list<std::ranges::range_value_t<C>>>
  requires std::ranges::range<R>
constexpr void assert_inplace_vector_equal(const C& c, R&& expected) {
  assert(std::cmp_equal(c.size(), std::ranges::distance(expected)));
  assert(std::ranges::equal(c, expected));
}

// For element types that can be compared with an int but not implicitly built from one, such as
// AliveTracker and ThrowingValue: assert_inplace_vector_equal(c, {1, 2, 3}) compares each element with
// the corresponding int.
template <class C>
  requires(!std::is_convertible_v<int, std::ranges::range_value_t<C>>)
constexpr void assert_inplace_vector_equal(const C& c, std::initializer_list<int> expected) {
  assert(c.size() == expected.size());
  auto it = expected.begin();
  for (const auto& elem : c)
    assert(elem == *it++);
}

template <class T, std::size_t N>
constexpr std::inplace_vector<T, N> make_inplace_vector(std::initializer_list<T> il) {
  std::inplace_vector<T, N> result;
  result.insert(result.end(), il.begin(), il.end());
  return result;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
struct ThrowingValue {
  inline static int alive       = 0;
  inline static int throw_after = -1;

  int value = 0;

  static void reset() {
    alive       = 0;
    throw_after = -1;
  }

  static void maybe_throw() {
    if (throw_after == 0)
      throw 1;
    if (throw_after > 0)
      --throw_after;
  }

  ThrowingValue() {
    maybe_throw();
    ++alive;
  }

  explicit ThrowingValue(int v) : value(v) {
    maybe_throw();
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

// Runs `op` once for every ThrowingValue operation it performs, making a different one throw each
// time. For n = 0, 1, 2, ...:
//
//   auto x = make();     // a fresh input; nothing throws while it is built
//   op(x);               // the n-th ThrowingValue operation performed here throws (counting from 0)
//   on_throw(x, n);      // only if op threw: assert what must still hold
//                        // x is destroyed: every ThrowingValue must have been destroyed exactly once
//
// The loop stops at the first n for which op(x) returns normally, which means every operation that
// could throw has been made to throw once.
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
