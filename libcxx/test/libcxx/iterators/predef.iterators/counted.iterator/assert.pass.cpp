//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: can-test-hardening-assertions-fast
// UNSUPPORTED: c++03, c++11, c++14, c++17

#include <iterator>
#include <limits>

#include "check_assertion.h"
#include "test_iterators.h"

int main(int, char**) {
  using Iter = std::counted_iterator<int*>;
  int a[]    = {1, 2, 3};
  Iter valid_i(a, 1);

  TEST_LIBCPP_ASSERT_FAILURE(Iter(a, -1), "__n must not be negative.");

  {
    Iter i;

    TEST_LIBCPP_ASSERT_FAILURE(*i, "Iterator is equal to or past end.");
    TEST_LIBCPP_ASSERT_FAILURE(i[999], "Subscript argument must be less than size.");
    TEST_LIBCPP_ASSERT_FAILURE(std::ranges::iter_move(i), "Iterator must not be past end of range.");
    TEST_LIBCPP_ASSERT_FAILURE(std::ranges::iter_swap(i, valid_i), "Iterators must not be past end of range.");
    TEST_LIBCPP_ASSERT_FAILURE(std::ranges::iter_swap(valid_i, i), "Iterators must not be past end of range.");
    std::ranges::iter_swap(valid_i, valid_i); // Ok
  }

  { // Check the `const` overload of `operator*`.
    const Iter i;

    TEST_LIBCPP_ASSERT_FAILURE(*i, "Iterator is equal to or past end.");
  }

  { // Check navigation past the end with a forward iterator.
    Iter i(a + 1, 0);

    TEST_LIBCPP_ASSERT_FAILURE(++i, "Iterator already at or past end.");
    TEST_LIBCPP_ASSERT_FAILURE(i++, "Iterator already at or past end.");
    TEST_LIBCPP_ASSERT_FAILURE(i += 1, "Cannot advance iterator past end.");
    TEST_LIBCPP_ASSERT_FAILURE(i -= -1, "Cannot advance iterator past end.");
    TEST_LIBCPP_ASSERT_FAILURE(
        i -= std::numeric_limits<Iter::difference_type>::min(), "Cannot advance iterator past end.");
  }

  { // Check the non-forward-iterator overload of postfix increment.
    using InputIter = std::counted_iterator<cpp17_input_iterator<int*> >;
    InputIter i(cpp17_input_iterator<int*>(a + 1), 0);

    TEST_LIBCPP_ASSERT_FAILURE(i++, "Iterator already at or past end.");
  }

  { // Valid navigation to and from the end remains accepted.
    Iter i(a, 2);
    ++i;
    i++;
    i -= 1;
    i += 1;
  }

  return 0;
}
