//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++20
// UNSUPPORTED: no-exceptions
// REQUIRES: can-test-hardening-assertions-fast

#include <iterator>
#include <cassert>
#include <concepts>
#include <cstddef>

#include "check_assertion.h"
#include "test_iterators.h"

template <class Pointer>
struct Sentinel {
  Pointer ptr = nullptr;

  Sentinel() = default;
  explicit Sentinel(Pointer p) : ptr(p) {}

  template <class OtherPointer>
    requires std::convertible_to<OtherPointer, Pointer>
  Sentinel(const Sentinel<OtherPointer>& other) : ptr(other.ptr) {}

  template <class Iter>
  friend bool operator==(const Sentinel& sentinel, const Iter& iter) {
    return sentinel.ptr == base(iter);
  }

  template <class Iter>
  friend auto operator-(const Sentinel& sentinel, const Iter& iter) {
    return sentinel.ptr - base(iter);
  }

  template <class Iter>
  friend auto operator-(const Iter& iter, const Sentinel& sentinel) {
    return base(iter) - sentinel.ptr;
  }
};

struct ThrowingSentinel {
  int* ptr = nullptr;

  operator Sentinel<int*>() const { throw 42; }

  template <class Iter>
  friend bool operator==(const ThrowingSentinel& sentinel, const Iter& iter) {
    return sentinel.ptr == base(iter);
  }
};

// Select the equality overload that does not require equality_comparable_with<Iter, Iter>.
struct NonComparableIterator {
  using value_type      = int;
  using difference_type = std::ptrdiff_t;

  int* ptr = nullptr;

  int& operator*() const { return *ptr; }
  NonComparableIterator& operator++() {
    ++ptr;
    return *this;
  }
  NonComparableIterator operator++(int) {
    NonComparableIterator old = *this;
    ++*this;
    return old;
  }
  friend int* base(NonComparableIterator iter) { return iter.ptr; }
};

template <class Iter>
using CommonIterator = std::common_iterator<Iter, Sentinel<int*>>;

template <class Iter>
CommonIterator<Iter> make_valueless(Iter iter, int* end) {
  CommonIterator<Iter> result(iter);
  std::common_iterator<Iter, ThrowingSentinel> source(ThrowingSentinel{end});
  try {
    result = source;
    assert(false);
  } catch (int value) {
    assert(value == 42);
  }
  return result;
}

template <class Iter>
void test_comparison(Iter iter, int* end) {
  auto valueless = make_valueless(iter, end);
  CommonIterator<Iter> valid(iter);

  TEST_LIBCPP_ASSERT_FAILURE(valueless == valid, "Attempted to compare a valueless common_iterator");
  TEST_LIBCPP_ASSERT_FAILURE(valid == valueless, "Attempted to compare a valueless common_iterator");
}

int main(int, char**) {
  int buffer[]   = {1, 2, 3};
  auto valueless = make_valueless(buffer, buffer + 3);

  // Different sentinel types select the converting constructor and assignment operator.
  using OtherIterator = std::common_iterator<int*, Sentinel<const int*>>;
  TEST_LIBCPP_ASSERT_FAILURE((void)OtherIterator(valueless), "Attempted to construct from a valueless common_iterator");

  static_assert(std::assignable_from<Sentinel<const int*>&, const Sentinel<int*>&>);
  OtherIterator destination(buffer);
  TEST_LIBCPP_ASSERT_FAILURE(destination = valueless, "Attempted to assign from a valueless common_iterator");

  static_assert(std::equality_comparable<int*>);
  static_assert(!std::equality_comparable<NonComparableIterator>);
  test_comparison(buffer, buffer + 3);
  test_comparison(NonComparableIterator{buffer}, buffer + 3);

  CommonIterator<int*> valid(buffer);
  TEST_LIBCPP_ASSERT_FAILURE(valueless - valid, "Attempted to subtract from a valueless common_iterator");
  TEST_LIBCPP_ASSERT_FAILURE(valid - valueless, "Attempted to subtract a valueless common_iterator");

  return 0;
}
