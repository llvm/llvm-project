//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++20

// <iterator>

// [reverse.iter.cons] Converting construction and assignment use u.current,
// a const lvalue, even when u.base() would return a temporary.

#include <cassert>
#include <concepts>
#include <cstddef>
#include <iterator>

struct Iter {
  using value_type      = int;
  using difference_type = std::ptrdiff_t;

  int* ptr;

  constexpr operator int*() const& { return ptr; }
  operator int*() && = delete;

  constexpr int& operator*() const { return *ptr; }
  constexpr Iter& operator++() {
    ++ptr;
    return *this;
  }
  constexpr Iter& operator--() {
    --ptr;
    return *this;
  }
  constexpr Iter operator++(int) { return Iter{ptr++}; }
  constexpr Iter operator--(int) { return Iter{ptr--}; }
  constexpr bool operator==(const Iter&) const = default;
};

static_assert(std::bidirectional_iterator<Iter>);
static_assert(std::convertible_to<const Iter&, int*>);
static_assert(std::assignable_from<int*&, const Iter&>);

constexpr bool test() {
  int a[] = {1, 2};
  const std::reverse_iterator<Iter> from(Iter{a + 2});
  std::reverse_iterator<int*> constructed(from);
  assert(constructed.base() == a + 2);

  std::reverse_iterator<int*> assigned;
  assigned = from;
  assert(assigned.base() == a + 2);
  return true;
}

int main(int, char**) {
  test();
  static_assert(test());
  return 0;
}
