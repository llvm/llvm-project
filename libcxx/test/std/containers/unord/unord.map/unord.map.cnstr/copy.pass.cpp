//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <unordered_map>

// template <class Key, class T, class Hash = hash<Key>, class Pred = equal_to<Key>,
//           class Alloc = allocator<pair<const Key, T>>>
// class unordered_map

// unordered_map(const unordered_map& u); // constexpr since C++26

#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <unordered_map>

#include "constexpr_hash.h"
#include "../../../test_compare.h"
#include "../../../test_hash.h"
#include "min_allocator.h"
#include "test_allocator.h"
#include "test_macros.h"

template <template <class Key> class Hash, class Alloc>
TEST_CONSTEXPR_CXX26 void test_alloc() {
  { // Simple check
    using V   = std::pair<const int, int>;
    using Map = std::unordered_map<int, int, Hash<int>, std::equal_to<int>, Alloc>;

    V arr[] = {V(1, 2), V(2, 4), V(3, 1)};
    const Map orig(std::begin(arr), std::end(arr));
    Map copy = orig;
    LIBCPP_ASSERT(copy.bucket_count() == 5);
    assert(copy.size() == 3);
    assert(copy.at(1) == 2);
    assert(copy.at(2) == 4);
    assert(copy.at(3) == 1);
    assert(static_cast<std::size_t>(std::distance(copy.begin(), copy.end())) == copy.size());
#ifdef TEST_IS_CONSTANT_EVALUATED
    // https://llvm.org/PR105174
    // TODO: Use std::fabs() instead once it becomes constexpr.
    auto arg = copy.load_factor() - (float)copy.size() / copy.bucket_count();
    arg      = (arg < 0) ? -arg : arg;
    assert(arg < FLT_EPSILON);
#else
    assert(std::fabs(copy.load_factor() - (float)copy.size() / copy.bucket_count()) < FLT_EPSILON);
#endif
    assert(copy.max_load_factor() == 1.f);

    // Check that orig is still what is expected
    LIBCPP_ASSERT(orig.bucket_count() == 5);
    assert(orig.size() == 3);
    assert(orig.at(1) == 2);
    assert(orig.at(2) == 4);
    assert(orig.at(3) == 1);
  }
  { // single element copy
    using V   = std::pair<const int, int>;
    using Map = std::unordered_map<int, int, Hash<int>, std::equal_to<int>, Alloc>;

    V arr[] = {V(1, 2)};
    const Map orig(std::begin(arr), std::end(arr));
    Map copy = orig;
    LIBCPP_ASSERT(copy.bucket_count() == 2);
    assert(copy.size() == 1);
    assert(copy.at(1) == 2);
    assert(static_cast<std::size_t>(std::distance(copy.begin(), copy.end())) == copy.size());
#ifdef TEST_IS_CONSTANT_EVALUATED
    // https://llvm.org/PR105174
    // TODO: Use std::fabs() instead once it becomes constexpr.
    auto arg = copy.load_factor() - (float)copy.size() / copy.bucket_count();
    arg      = (arg < 0) ? -arg : arg;
    assert(arg < FLT_EPSILON);
#else
    assert(std::fabs(copy.load_factor() - (float)copy.size() / copy.bucket_count()) < FLT_EPSILON);
#endif
    assert(copy.max_load_factor() == 1.f);

    // Check that orig is still what is expected
    LIBCPP_ASSERT(orig.bucket_count() == 2);
    assert(orig.size() == 1);
    assert(orig.at(1) == 2);
  }
  { // Copy empty map
    using Map = std::unordered_map<int, int, Hash<int>, std::equal_to<int>, Alloc>;

    const Map orig;
    Map copy = orig;
    LIBCPP_ASSERT(copy.bucket_count() == 0);
    assert(copy.size() == 0);
    assert(static_cast<std::size_t>(std::distance(copy.begin(), copy.end())) == copy.size());
    assert(copy.max_load_factor() == 1.f);

    // Check that orig is still what is expected
    LIBCPP_ASSERT(orig.bucket_count() == 0);
    assert(orig.size() == 0);
  }
  { // Ensure that the hash function is copied
    using Map = std::unordered_map<int, int, test_hash<int, Hash>, std::equal_to<int>, Alloc>;
    const Map orig(0, test_hash<int, Hash>(23));
    Map copy = orig;
    assert(copy.hash_function() == (test_hash<int, Hash>(23)));

    // Check that orig is still what is expected
    assert(orig.hash_function() == (test_hash<int, Hash>(23)));
  }
  { // Ensure that the quality comparator is copied
    using Map = std::unordered_map<int, int, Hash<int>, test_equal_to<int>, Alloc>;
    const Map orig(0, Hash<int>(), test_equal_to<int>(56));
    Map copy = orig;
    assert(copy.key_eq() == test_equal_to<int>(56));

    // Check that orig is still what is expected
    assert(orig.key_eq() == test_equal_to<int>(56));
  }
}

template <template <class Key> class Hash = std::hash >
TEST_CONSTEXPR_CXX26 bool test() {
  test_alloc<Hash, std::allocator<std::pair<const int, int> > >();
  test_alloc<Hash, min_allocator<std::pair<const int, int> > >();

  { // Ensure that the allocator is copied
    using V   = std::pair<const int, int>;
    using Map = std::unordered_map<int, int, Hash<int>, std::equal_to<int>, test_allocator<V> >;

    V arr[] = {V(1, 1), V(2, 3), V(3, 6)};
    const Map orig(begin(arr), end(arr), 0, Hash<int>(), std::equal_to<int>(), test_allocator<V>(10));
    Map copy = orig;
    assert(copy.size() == 3);
    assert(copy.get_allocator() == test_allocator<V>(10));

    // Check that orig is still what is expected
    assert(orig.size() == 3);
    assert(orig.get_allocator() == test_allocator<V>(10));
    assert(orig.get_allocator().get_id() != test_alloc_base::moved_value);
  }

  { // Ensure that soccc is handled properly
    using V   = std::pair<const int, int>;
    using Map = std::unordered_map<int, int, Hash<int>, std::equal_to<int>, other_allocator<V> >;

    V arr[] = {V(1, 1), V(2, 3), V(3, 6)};
    const Map orig(begin(arr), end(arr), 0, Hash<int>(), std::equal_to<int>(), other_allocator<V>(10));
    Map copy = orig;
    assert(copy.size() == 3);
    assert(copy.get_allocator() == other_allocator<V>(-2));

    // Check that orig is still what is expected
    assert(orig.size() == 3);
    assert(orig.get_allocator() == other_allocator<V>(10));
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
