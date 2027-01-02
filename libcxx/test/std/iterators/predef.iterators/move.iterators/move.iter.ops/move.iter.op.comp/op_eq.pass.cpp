//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <iterator>

// move_iterator

// template <class Iter1, class Iter2>
//   bool operator==(const move_iterator<Iter1>& x, const move_iterator<Iter2>& y);
//
//  constexpr in C++17

#include <iterator>
#include <cassert>

#include "test_comparisons.h"
#include "test_macros.h"
#include "test_iterators.h"

#if TEST_STD_VER >= 20
static_assert(HasOperatorEqual<std::move_iterator<int*>, std::move_iterator<const int*>>);
static_assert(!HasOperatorEqual<std::move_iterator<int*>, std::move_iterator<double*>>);
static_assert(!HasOperatorEqual<std::move_iterator<cpp20_input_iterator<int*>>>);
#endif

// move_iterator's operator== calls the underlying iterator's operator==
struct CustomIt {
  using value_type = int;
  using difference_type = int;
  using reference = int&;
  using pointer = int*;
  using iterator_category = std::input_iterator_tag;
  CustomIt() = default;
  TEST_CONSTEXPR_CXX17 explicit CustomIt(int* p) : p_(p) {}
  int& operator*() const;
  CustomIt& operator++();
  CustomIt operator++(int);
  TEST_CONSTEXPR_CXX17 friend bool operator==(const CustomIt& a, const CustomIt& b) { return a.p_ == b.p_; }
  int *p_ = nullptr;
};

#if TEST_STD_VER >= 20
template <class Result>
struct EqualityIterator : CustomIt {
  friend constexpr Result operator==(const EqualityIterator&, const EqualityIterator&) { return {}; }
};

template <class Result>
using MoveIt = std::move_iterator<EqualityIterator<Result>>;

struct ExplicitOnly {
  explicit operator bool() const;
};
static_assert(!HasOperatorEqual<MoveIt<ExplicitOnly>>);

// Only implicit conversion of the comparison result is required.
struct ImplicitOnly {
  constexpr operator int() const { return 1; }
  explicit operator bool() const = delete;
};
static_assert(MoveIt<ImplicitOnly>{} == MoveIt<ImplicitOnly>{});
#endif

#if TEST_STD_VER >= 23
struct Immovable {
  Immovable()                 = default;
  Immovable(const Immovable&) = delete;
  constexpr operator bool(this Immovable) { return true; }
};
static_assert(MoveIt<Immovable>{} == MoveIt<Immovable>{});
#endif

template <class It>
TEST_CONSTEXPR_CXX17 void test_one()
{
  int a[] = {3, 1, 4};
  const std::move_iterator<It> r1 = std::move_iterator<It>(It(a));
  const std::move_iterator<It> r2 = std::move_iterator<It>(It(a));
  const std::move_iterator<It> r3 = std::move_iterator<It>(It(a + 2));
  ASSERT_SAME_TYPE(decltype(r1 == r2), bool);
  assert( (r1 == r1));
  assert( (r1 == r2));
  assert( (r2 == r1));
  assert(!(r1 == r3));
  assert(!(r3 == r1));
}

TEST_CONSTEXPR_CXX17 bool test()
{
  test_one<CustomIt>();
  test_one<cpp17_input_iterator<int*> >();
  test_one<forward_iterator<int*> >();
  test_one<bidirectional_iterator<int*> >();
  test_one<random_access_iterator<int*> >();
  test_one<int*>();
  test_one<const int*>();

#if TEST_STD_VER > 17
  test_one<contiguous_iterator<int*>>();
  test_one<three_way_contiguous_iterator<int*>>();
#endif

  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER > 14
  static_assert(test());
#endif

  return 0;
}
