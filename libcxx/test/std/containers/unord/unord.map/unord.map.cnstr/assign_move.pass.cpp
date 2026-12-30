//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03

// <unordered_map>

// template <class Key, class T, class Hash = hash<Key>, class Pred = equal_to<Key>,
//           class Alloc = allocator<pair<const Key, T>>>
// class unordered_map

// unordered_map& operator=(unordered_map&& u); // constexpr since C++26

#include <unordered_map>
#include <string>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstddef>

#include "constexpr_hash.h"
#include "test_macros.h"
#include "../../../test_compare.h"
#include "../../../test_hash.h"
#include "test_allocator.h"
#include "min_allocator.h"

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  {
    typedef test_allocator<std::pair<const int, std::string> > A;
    typedef std::unordered_map<int, std::string, test_hash<int, Hash>, test_equal_to<int>, A > C;
    typedef std::pair<int, std::string> P;
    P a[] = {
        P(1, "one"),
        P(2, "two"),
        P(3, "three"),
        P(4, "four"),
        P(1, "four"),
        P(2, "four"),
    };
    C c0(a, a + sizeof(a) / sizeof(a[0]), 7, test_hash<int, Hash>(8), test_equal_to<int>(9), A(10));
    C c(a, a + 2, 7, test_hash<int, Hash>(2), test_equal_to<int>(3), A(4));
    c = std::move(c0);
    LIBCPP_ASSERT(c.bucket_count() == 7);
    assert(c.size() == 4);
    assert(c.at(1) == "one");
    assert(c.at(2) == "two");
    assert(c.at(3) == "three");
    assert(c.at(4) == "four");
    assert(c.hash_function() == (test_hash<int, Hash>(8)));
    assert(c.key_eq() == test_equal_to<int>(9));
    assert(c.get_allocator() == A(4));
    assert(!c.empty());
    assert(static_cast<std::size_t>(std::distance(c.begin(), c.end())) == c.size());
    assert(static_cast<std::size_t>(std::distance(c.cbegin(), c.cend())) == c.size());
#ifdef TEST_IS_CONSTANT_EVALUATED
    // https://llvm.org/PR105174
    // TODO: Use std::fabs() instead once it becomes constexpr.
    auto arg = c.load_factor() - (float)c.size() / c.bucket_count();
    arg      = (arg < 0) ? -arg : arg;
    assert(arg < FLT_EPSILON);
#else
    assert(std::fabs(c.load_factor() - (float)c.size() / c.bucket_count()) < FLT_EPSILON);
#endif
    assert(c.max_load_factor() == 1);
  }
  {
    typedef test_allocator<std::pair<const int, std::string> > A;
    typedef std::unordered_map<int, std::string, test_hash<int, Hash>, test_equal_to<int>, A > C;
    typedef std::pair<int, std::string> P;
    P a[] = {
        P(1, "one"),
        P(2, "two"),
        P(3, "three"),
        P(4, "four"),
        P(1, "four"),
        P(2, "four"),
    };
    C c0(a, a + sizeof(a) / sizeof(a[0]), 7, test_hash<int, Hash>(8), test_equal_to<int>(9), A(10));
    C c(a, a + 2, 7, test_hash<int, Hash>(2), test_equal_to<int>(3), A(10));
    typename C::iterator it0 = c0.begin();
    c               = std::move(c0);
    LIBCPP_ASSERT(c.bucket_count() == 7);
    assert(c.size() == 4);
    assert(c.at(1) == "one");
    assert(c.at(2) == "two");
    assert(c.at(3) == "three");
    assert(c.at(4) == "four");
    assert(c.hash_function() == (test_hash<int, Hash>(8)));
    assert(c.key_eq() == test_equal_to<int>(9));
    assert(c.get_allocator() == A(10));
    assert(!c.empty());
    assert(static_cast<std::size_t>(std::distance(c.begin(), c.end())) == c.size());
    assert(static_cast<std::size_t>(std::distance(c.cbegin(), c.cend())) == c.size());
#ifdef TEST_IS_CONSTANT_EVALUATED
    // https://llvm.org/PR105174
    // TODO: Use std::fabs() instead once it becomes constexpr.
    auto arg = c.load_factor() - (float)c.size() / c.bucket_count();
    arg      = (arg < 0) ? -arg : arg;
    assert(arg < FLT_EPSILON);
#else
    assert(std::fabs(c.load_factor() - (float)c.size() / c.bucket_count()) < FLT_EPSILON);
#endif
    assert(c.max_load_factor() == 1);
    assert(c0.size() == 0);
    assert(it0 == c.begin()); // Iterators remain valid
  }
  {
    typedef other_allocator<std::pair<const int, std::string> > A;
    typedef std::unordered_map<int, std::string, test_hash<int, Hash>, test_equal_to<int>, A > C;
    typedef std::pair<int, std::string> P;
    P a[] = {
        P(1, "one"),
        P(2, "two"),
        P(3, "three"),
        P(4, "four"),
        P(1, "four"),
        P(2, "four"),
    };
    C c0(a, a + sizeof(a) / sizeof(a[0]), 7, test_hash<int, Hash>(8), test_equal_to<int>(9), A(10));
    C c(a, a + 2, 7, test_hash<int, Hash>(2), test_equal_to<int>(3), A(4));
    typename C::iterator it0 = c0.begin();
    c               = std::move(c0);
    LIBCPP_ASSERT(c.bucket_count() == 7);
    assert(c.size() == 4);
    assert(c.at(1) == "one");
    assert(c.at(2) == "two");
    assert(c.at(3) == "three");
    assert(c.at(4) == "four");
    assert(c.hash_function() == (test_hash<int, Hash>(8)));
    assert(c.key_eq() == test_equal_to<int>(9));
    assert(c.get_allocator() == A(10));
    assert(!c.empty());
    assert(static_cast<std::size_t>(std::distance(c.begin(), c.end())) == c.size());
    assert(static_cast<std::size_t>(std::distance(c.cbegin(), c.cend())) == c.size());
#ifdef TEST_IS_CONSTANT_EVALUATED
    // https://llvm.org/PR105174
    // TODO: Use std::fabs() instead once it becomes constexpr.
    auto arg = c.load_factor() - (float)c.size() / c.bucket_count();
    arg      = (arg < 0) ? -arg : arg;
    assert(arg < FLT_EPSILON);
#else
    assert(std::fabs(c.load_factor() - (float)c.size() / c.bucket_count()) < FLT_EPSILON);
#endif
    assert(c.max_load_factor() == 1);
    assert(c0.size() == 0);
    assert(it0 == c.begin()); // Iterators remain valid
  }
  {
    typedef min_allocator<std::pair<const int, std::string> > A;
    typedef std::unordered_map<int, std::string, test_hash<int, Hash>, test_equal_to<int>, A > C;
    typedef std::pair<int, std::string> P;
    P a[] = {
        P(1, "one"),
        P(2, "two"),
        P(3, "three"),
        P(4, "four"),
        P(1, "four"),
        P(2, "four"),
    };
    C c0(a, a + sizeof(a) / sizeof(a[0]), 7, test_hash<int, Hash>(8), test_equal_to<int>(9), A());
    C c(a, a + 2, 7, test_hash<int, Hash>(2), test_equal_to<int>(3), A());
    typename C::iterator it0 = c0.begin();
    c               = std::move(c0);
    LIBCPP_ASSERT(c.bucket_count() == 7);
    assert(c.size() == 4);
    assert(c.at(1) == "one");
    assert(c.at(2) == "two");
    assert(c.at(3) == "three");
    assert(c.at(4) == "four");
    assert(c.hash_function() == (test_hash<int, Hash>(8)));
    assert(c.key_eq() == test_equal_to<int>(9));
    assert(c.get_allocator() == A());
    assert(!c.empty());
    assert(static_cast<std::size_t>(std::distance(c.begin(), c.end())) == c.size());
    assert(static_cast<std::size_t>(std::distance(c.cbegin(), c.cend())) == c.size());
#ifdef TEST_IS_CONSTANT_EVALUATED
    // https://llvm.org/PR105174
    // TODO: Use std::fabs() instead once it becomes constexpr.
    auto arg = c.load_factor() - (float)c.size() / c.bucket_count();
    arg      = (arg < 0) ? -arg : arg;
    assert(arg < FLT_EPSILON);
#else
    assert(std::fabs(c.load_factor() - (float)c.size() / c.bucket_count()) < FLT_EPSILON);
#endif
    assert(c.max_load_factor() == 1);
    assert(c0.size() == 0);
    assert(it0 == c.begin()); // Iterators remain valid
  }

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test<support::constexpr_hash>());
#endif
  test();
  return 0;
}
