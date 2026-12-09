//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <algorithm>

// template<BidirectionalIterator Iter, Predicate<auto, Iter::value_type> Pred>
//   requires ShuffleIterator<Iter>
//         && CopyConstructible<Pred>
//   constexpr Iter  // constexpr in C++20
//   partition(Iter first, Iter last, Pred pred);

#include <algorithm>
#include <cassert>


#include "test_macros.h"
#include "test_iterators.h"

struct is_odd
{
    TEST_CONSTEXPR bool operator()(const int& i) const {return i & 1;}
};

template <class Iter>
TEST_CONSTEXPR_CXX20 bool
test()
{
    // check mixed
    int ia[] = {1, 2, 3, 4, 5, 6, 7, 8 ,9};
    const unsigned sa = sizeof(ia)/sizeof(ia[0]);
    Iter r = std::partition(Iter(ia), Iter(ia + sa), is_odd());
    assert(base(r) == ia + 5);
    for (int* i = ia; i < base(r); ++i)
        assert(is_odd()(*i));
    for (int* i = base(r); i < ia+sa; ++i)
        assert(!is_odd()(*i));
    // check empty
    r = std::partition(Iter(ia), Iter(ia), is_odd());
    assert(base(r) == ia);
    // check all false
    for (unsigned i = 0; i < sa; ++i)
        ia[i] = 2*i;
    r = std::partition(Iter(ia), Iter(ia+sa), is_odd());
    assert(base(r) == ia);
    // check all true
    for (unsigned i = 0; i < sa; ++i)
        ia[i] = 2*i+1;
    r = std::partition(Iter(ia), Iter(ia+sa), is_odd());
    assert(base(r) == ia+sa);
    // check all true but last
    for (unsigned i = 0; i < sa; ++i)
        ia[i] = 2*i+1;
    ia[sa-1] = 10;
    r = std::partition(Iter(ia), Iter(ia+sa), is_odd());
    assert(base(r) == ia+sa-1);
    for (int* i = ia; i < base(r); ++i)
        assert(is_odd()(*i));
    for (int* i = base(r); i < ia+sa; ++i)
        assert(!is_odd()(*i));
    // check all true but first
    for (unsigned i = 0; i < sa; ++i)
        ia[i] = 2*i+1;
    ia[0] = 10;
    r = std::partition(Iter(ia), Iter(ia+sa), is_odd());
    assert(base(r) == ia+sa-1);
    for (int* i = ia; i < base(r); ++i)
        assert(is_odd()(*i));
    for (int* i = base(r); i < ia+sa; ++i)
        assert(!is_odd()(*i));
    // check all false but last
    for (unsigned i = 0; i < sa; ++i)
        ia[i] = 2*i;
    ia[sa-1] = 11;
    r = std::partition(Iter(ia), Iter(ia+sa), is_odd());
    assert(base(r) == ia+1);
    for (int* i = ia; i < base(r); ++i)
        assert(is_odd()(*i));
    for (int* i = base(r); i < ia+sa; ++i)
        assert(!is_odd()(*i));
    // check all false but first
    for (unsigned i = 0; i < sa; ++i)
        ia[i] = 2*i;
    ia[0] = 11;
    r = std::partition(Iter(ia), Iter(ia+sa), is_odd());
    assert(base(r) == ia+1);
    for (int* i = ia; i < base(r); ++i)
        assert(is_odd()(*i));
    for (int* i = base(r); i < ia+sa; ++i)
        assert(!is_odd()(*i));

    return true;
}

struct counting_pred {
    unsigned* calls;
    TEST_CONSTEXPR_CXX14 bool operator()(int x) const {
        ++(*calls);
        return (x & 1) != 0;
    }
};

template <class Iter>
TEST_CONSTEXPR_CXX20 bool test_large() {
    const unsigned sizes[] = {127, 128, 129, 191, 192, 193, 255, 256, 257, 513};
    int buf[513]           = {};
    for (unsigned si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        const unsigned n = sizes[si];
        // Pattern 0: alternating, 1: all false, 2: all true, 3: dense (false then true),
        // 4: phase-shifted dense (one extra false in right half), 5: mostly false (left drain),
        // 6: mostly true (right drain), 7: pseudo-random
        for (unsigned pat = 0; pat < 8; ++pat) {
            unsigned expected_true = 0;
            unsigned state         = 1234567u + n * 31u + pat * 97u;
            for (unsigned i = 0; i < n; ++i) {
                bool is_true = false;
                if (pat == 0)
                    is_true = (i & 1) != 0;
                else if (pat == 1)
                    is_true = false;
                else if (pat == 2)
                    is_true = true;
                else if (pat == 3)
                    is_true = (i >= n / 2);
                else if (pat == 4)
                    is_true = (i >= n / 2) && (i != n - 3);
                else if (pat == 5)
                    is_true = (i % 17 == 0);
                else if (pat == 6)
                    is_true = (i % 17 != 0);
                else {
                    state   = state * 1664525u + 1013904223u;
                    is_true = ((state >> 24) & 1u) != 0;
                }
                buf[i] = static_cast<int>(i * 2 + (is_true ? 1 : 0));
                expected_true += is_true ? 1 : 0;
            }
            unsigned pred_calls = 0;
            Iter r              = std::partition(Iter(buf), Iter(buf + n), counting_pred{&pred_calls});
            assert(static_cast<unsigned>(base(r) - buf) == expected_true);
            assert(pred_calls <= n);
            for (int* p = buf; p < base(r); ++p)
                assert((*p & 1) != 0);
            for (int* p = base(r); p < buf + n; ++p)
                assert((*p & 1) == 0);
        }
    }
    return true;
}

int main(int, char**)
{
    test<forward_iterator<int*> >();
    test<bidirectional_iterator<int*> >();
    test<random_access_iterator<int*> >();
    test<int*>();

    test_large<forward_iterator<int*> >();
    test_large<bidirectional_iterator<int*> >();
    test_large<random_access_iterator<int*> >();
    test_large<int*>();

#if TEST_STD_VER >= 20
    static_assert(test<forward_iterator<int*>>());
    static_assert(test<bidirectional_iterator<int*>>());
    static_assert(test<random_access_iterator<int*>>());
    static_assert(test<int*>());
    static_assert(test_large<int*>());
#endif

    return 0;
}
