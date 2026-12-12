//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <algorithm>

// template<ForwardIterator Iter>
//   requires EqualityComparable<Iter::value_type>
//   constexpr Iter  // constexpr after C++17
//   adjacent_find(Iter first, Iter last);

#include <algorithm>
#include <cassert>
#include <iterator>

#include "test_macros.h"
#include "test_iterators.h"

#if TEST_STD_VER >= 11
void test() {
  int a[129];
  const int* ca = a;
  for (unsigned n : {31, 32, 33, 63, 64, 65, 129}) {
    for (unsigned i = 0; i < n; ++i)
      a[i] = static_cast<int>(i * 2);
    assert(std::adjacent_find(ca, ca + n) == ca + n);
    for (unsigned pos = 0; pos + 1 < n; ++pos) {
      int saved  = a[pos + 1];
      a[pos + 1] = a[pos];
      assert(std::adjacent_find(ca, ca + n) == ca + pos);
      a[pos + 1] = saved;
    }
  }
}
#endif

#if TEST_STD_VER > 17
TEST_CONSTEXPR bool test_constexpr() {
    int ia[] = {0, 1, 2, 2, 0, 1, 2, 3};
    int ib[] = {0, 1, 2, 7, 0, 1, 2, 3};

    return  (std::adjacent_find(std::begin(ia), std::end(ia)) == ia+2)
         && (std::adjacent_find(std::begin(ib), std::end(ib)) == std::end(ib))
         ;
    }
#endif

int main(int, char**)
{
    int ia[] = {0, 1, 2, 2, 0, 1, 2, 3};
    const unsigned sa = sizeof(ia)/sizeof(ia[0]);
    assert(std::adjacent_find(forward_iterator<const int*>(ia),
                              forward_iterator<const int*>(ia + sa)) ==
                              forward_iterator<const int*>(ia+2));
    assert(std::adjacent_find(forward_iterator<const int*>(ia),
                              forward_iterator<const int*>(ia)) ==
                              forward_iterator<const int*>(ia));
    assert(std::adjacent_find(forward_iterator<const int*>(ia+3),
                              forward_iterator<const int*>(ia + sa)) ==
                              forward_iterator<const int*>(ia+sa));

#if TEST_STD_VER >= 11
    test();
#endif

#if TEST_STD_VER > 17
    static_assert(test_constexpr());
#endif

  return 0;
}
