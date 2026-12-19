//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <algorithm>

// template<RandomAccessIterator Iter>
//   requires ShuffleIterator<Iter> && LessThanComparable<Iter::value_type>
//   constexpr void  // constexpr in C++20
//   partial_sort(Iter first, Iter middle, Iter last);

#include <algorithm>
#include <cassert>

#include "test_macros.h"
#include "test_iterators.h"
#include "MoveOnly.h"

template<class T, class Iter>
TEST_CONSTEXPR_CXX20 bool test()
{
    int orig[15] = {3,1,4,1,5, 9,2,6,5,3, 5,8,9,7,9};
    T work[15] = {3,1,4,1,5, 9,2,6,5,3, 5,8,9,7,9};
    for (int n = 0; n < 15; ++n) {
        for (int m = 0; m <= n; ++m) {
            std::partial_sort(Iter(work), Iter(work+m), Iter(work+n));
            assert(std::is_sorted(work, work+m));
            assert(std::is_permutation(work, work+n, orig));
            // No element in the unsorted portion is less than any element in the sorted portion.
            for (int i = m; i < n; ++i) {
                assert(m == 0 || !(work[i] < work[m-1]));
            }
            std::copy(orig, orig+15, work);
        }
    }

    {
        T input[] = {3, 4, 2, 5, 1};
        std::partial_sort(Iter(input), Iter(input + 3), Iter(input + 5));
        assert(input[0] == 1);
        assert(input[1] == 2);
        assert(input[2] == 3);
        assert(input[3] + input[4] == 4 + 5);
    }
    return true;
}

template <class T, class Iter>
void test_large() {
    const int n      = 300;
    const int ks[]   = {0, 1, 32, 64, 65, 150, 299, 300};
    int orig[n]      = {};
    int expected[n]  = {};
    T work[n];
    for (int pat = 0; pat < 5; ++pat) {
        unsigned state = 98765u + static_cast<unsigned>(pat) * 131u;
        for (int i = 0; i < n; ++i) {
            if (pat == 0)
                orig[i] = i;
            else if (pat == 1)
                orig[i] = n - i;
            else if (pat == 2)
                orig[i] = 7;
            else if (pat == 3)
                orig[i] = (i < n / 2) ? i : (n - i);
            else {
                state   = state * 1664525u + 1013904223u;
                orig[i] = static_cast<int>(state >> 16);
            }
            expected[i] = orig[i];
        }
        std::sort(expected, expected + n);

        for (unsigned ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ++ki) {
            const int k = ks[ki];
            for (int i = 0; i < n; ++i)
                work[i] = T(orig[i]);
            std::partial_sort(Iter(work), Iter(work + k), Iter(work + n));
            for (int i = 0; i < k; ++i)
                assert(work[i] == T(expected[i]));
            for (int i = k; i < n; ++i)
                assert(k == 0 || !(work[i] < work[k - 1]));
        }
    }
}

int main(int, char**)
{
    int i = 42;
    std::partial_sort(&i, &i, &i);  // no-op
    assert(i == 42);

    test<int, random_access_iterator<int*> >();
    test<int, int*>();
    test_large<int, random_access_iterator<int*> >();
    test_large<int, int*>();

#if TEST_STD_VER >= 11
    test<MoveOnly, random_access_iterator<MoveOnly*>>();
    test<MoveOnly, MoveOnly*>();
    test_large<MoveOnly, random_access_iterator<MoveOnly*>>();
    test_large<MoveOnly, MoveOnly*>();
#endif

#if TEST_STD_VER >= 20
    static_assert(test<int, random_access_iterator<int*>>());
    static_assert(test<int, int*>());
    static_assert(test<MoveOnly, random_access_iterator<MoveOnly*>>());
    static_assert(test<MoveOnly, MoveOnly*>());
#endif

    return 0;
}
