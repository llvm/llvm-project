//===- SmallVectorTest.cpp - Tests for rts::SmallVector ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm-rts/ADT/SmallVector.h"
#include "TestUtils.h"
#include "gtest/gtest.h"
#include <memory>
#include <type_traits>
#include <utility>

namespace {

/// Type-parameterized test fixture so each test runs against multiple
/// INLINE_THRESHOLD values, exercising both the inline and dynamic paths.
template <typename Config> class SmallVectorTest : public ::testing::Test {};

template <size_t N> struct InlineThreshold {
  template <typename T> using Vec = llvm_rts::SmallVector<T, N, TestOps>;
  static constexpr size_t value = N;
};

using InlineThresholds =
    ::testing::Types<InlineThreshold<0>, InlineThreshold<1>, InlineThreshold<8>,
                     InlineThreshold<16>>;
TYPED_TEST_SUITE(SmallVectorTest, InlineThresholds);

//===----------------------------------------------------------------------===//
// Construction
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, DefaultConstruction) {
  typename TypeParam::template Vec<int> v;
  EXPECT_EQ(v.size(), 0u);
  EXPECT_TRUE(v.empty());
}

TYPED_TEST(SmallVectorTest, CopyListDefaultConstruction) {
  using Vec = typename TypeParam::template Vec<int>;
  static_assert(std::is_nothrow_default_constructible<Vec>::value, "");

  Vec v = {};
  auto make_empty = []() -> Vec { return {}; };
  Vec v2 = make_empty();
  EXPECT_TRUE(v.empty());
  EXPECT_TRUE(v2.empty());
}

TYPED_TEST(SmallVectorTest, ConstructWithCapacity) {
  using Vec = typename TypeParam::template Vec<int>;
  // Capacity constructor must remain explicit.
  static_assert(!std::is_convertible<size_t, Vec>::value, "");
  Vec v(10);
  EXPECT_EQ(v.size(), 0u);
  EXPECT_TRUE(v.empty());
}

TYPED_TEST(SmallVectorTest, ConstructWithData) {
  int data[] = {1, 2, 3, 4, 5};
  typename TypeParam::template Vec<int> v(data, 5);

  EXPECT_EQ(v.size(), 5u);
  EXPECT_EQ(v[0], 1);
  EXPECT_EQ(v[1], 2);
  EXPECT_EQ(v[2], 3);
  EXPECT_EQ(v[3], 4);
  EXPECT_EQ(v[4], 5);
}

//===----------------------------------------------------------------------===//
// Copy Semantics
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, CopyConstruction) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v1(data, 3);
  typename TypeParam::template Vec<int> v2(v1);

  EXPECT_EQ(v2.size(), 3u);
  EXPECT_EQ(v2[0], 1);
  EXPECT_EQ(v2[1], 2);
  EXPECT_EQ(v2[2], 3);

  // Modify v1, v2 should be unchanged
  v1[0] = 100;
  EXPECT_EQ(v2[0], 1);
}

TYPED_TEST(SmallVectorTest, CopyAssignment) {
  int data1[] = {1, 2, 3};
  int data2[] = {4, 5};
  typename TypeParam::template Vec<int> v1(data1, 3);
  typename TypeParam::template Vec<int> v2(data2, 2);

  v2 = v1;

  EXPECT_EQ(v2.size(), 3u);
  EXPECT_EQ(v2[0], 1);
  EXPECT_EQ(v2[1], 2);
  EXPECT_EQ(v2[2], 3);
}

TYPED_TEST(SmallVectorTest, SelfCopyAssignment) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v(data, 3);

  typename TypeParam::template Vec<int> &v_ref = v;
  v = v_ref; // Avoid self-assignment warning

  EXPECT_EQ(v.size(), 3u);
  EXPECT_EQ(v[0], 1);
}

//===----------------------------------------------------------------------===//
// Move Semantics
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, MoveConstruction) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v1(data, 3);
  typename TypeParam::template Vec<int> v2(std::move(v1));

  EXPECT_EQ(v2.size(), 3u);
  EXPECT_EQ(v2[0], 1);
  EXPECT_EQ(v2[1], 2);
  EXPECT_EQ(v2[2], 3);

  // v1 should be empty after move
  EXPECT_EQ(v1.size(), 0u);
}

TYPED_TEST(SmallVectorTest, MoveAssignment) {
  int data1[] = {1, 2, 3};
  int data2[] = {4, 5};
  typename TypeParam::template Vec<int> v1(data1, 3);
  typename TypeParam::template Vec<int> v2(data2, 2);

  v2 = std::move(v1);

  EXPECT_EQ(v2.size(), 3u);
  EXPECT_EQ(v2[0], 1);
  EXPECT_EQ(v1.size(), 0u);
}

TYPED_TEST(SmallVectorTest, SelfMoveAssignment) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v(data, 3);

  typename TypeParam::template Vec<int> &v_ref = v;
  v = std::move(v_ref); // Avoid self-move warning

  // Self-move should leave object in valid state
  EXPECT_EQ(v.size(), 3u);
  EXPECT_EQ(v[0], 1);
}

//===----------------------------------------------------------------------===//
// push_back
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, PushBackToEmpty) {
  typename TypeParam::template Vec<int> v;

  v.push_back(42);

  EXPECT_EQ(v.size(), 1u);
  EXPECT_EQ(v[0], 42);
}

TYPED_TEST(SmallVectorTest, PushBackMultiple) {
  typename TypeParam::template Vec<int> v;

  v.push_back(1);
  v.push_back(2);
  v.push_back(3);
  v.push_back(4);
  v.push_back(5);

  EXPECT_EQ(v.size(), 5u);
  EXPECT_EQ(v[0], 1);
  EXPECT_EQ(v[1], 2);
  EXPECT_EQ(v[2], 3);
  EXPECT_EQ(v[3], 4);
  EXPECT_EQ(v[4], 5);
}

TYPED_TEST(SmallVectorTest, PushBackGrowth) {
  typename TypeParam::template Vec<int> v;

  // Push many elements to trigger multiple resizes
  for (int i = 0; i < 100; ++i)
    v.push_back(i);

  EXPECT_EQ(v.size(), 100u);
  for (int i = 0; i < 100; ++i)
    EXPECT_EQ(v[i], i);
}

TYPED_TEST(SmallVectorTest, PushBackOwnElement) {
  typename TypeParam::template Vec<int> v;

  // Push a reference to an element across multiple resizes
  v.push_back(42);
  for (int i = 0; i < 100; ++i)
    v.push_back(v[0]);

  EXPECT_EQ(v.size(), 101u);
  for (int i = 0; i <= 100; ++i)
    EXPECT_EQ(v[i], 42);
}

//===----------------------------------------------------------------------===//
// clear
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, Clear) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v(data, 3);

  EXPECT_EQ(v.size(), 3u);

  v.clear();

  EXPECT_EQ(v.size(), 0u);
  EXPECT_TRUE(v.empty());
}

TYPED_TEST(SmallVectorTest, ClearEmpty) {
  typename TypeParam::template Vec<int> v;

  v.clear();

  EXPECT_EQ(v.size(), 0u);
  EXPECT_TRUE(v.empty());
}

TYPED_TEST(SmallVectorTest, PushBackAfterClear) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v(data, 3);

  v.clear();
  v.push_back(42);

  EXPECT_EQ(v.size(), 1u);
  EXPECT_EQ(v[0], 42);
}

//===----------------------------------------------------------------------===//
// empty
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, EmptyOnDefault) {
  typename TypeParam::template Vec<int> v;
  EXPECT_TRUE(v.empty());
}

TYPED_TEST(SmallVectorTest, NotEmptyAfterPush) {
  typename TypeParam::template Vec<int> v;
  v.push_back(1);
  EXPECT_FALSE(v.empty());
}

TYPED_TEST(SmallVectorTest, EmptyAfterClear) {
  typename TypeParam::template Vec<int> v;
  v.push_back(1);
  v.clear();
  EXPECT_TRUE(v.empty());
}

//===----------------------------------------------------------------------===//
// contains
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, ContainsFound) {
  int data[] = {1, 2, 3, 4, 5};
  typename TypeParam::template Vec<int> v(data, 5);

  EXPECT_TRUE(v.contains(1));
  EXPECT_TRUE(v.contains(3));
  EXPECT_TRUE(v.contains(5));
}

TYPED_TEST(SmallVectorTest, ContainsNotFound) {
  int data[] = {1, 2, 3, 4, 5};
  typename TypeParam::template Vec<int> v(data, 5);

  EXPECT_FALSE(v.contains(0));
  EXPECT_FALSE(v.contains(6));
  EXPECT_FALSE(v.contains(-1));
}

TYPED_TEST(SmallVectorTest, ContainsEmpty) {
  typename TypeParam::template Vec<int> v;

  EXPECT_FALSE(v.contains(0));
  EXPECT_FALSE(v.contains(1));
}

//===----------------------------------------------------------------------===//
// is_set_equal
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, IsSetEqualSameOrder) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v1(data, 3);
  typename TypeParam::template Vec<int> v2(data, 3);

  EXPECT_TRUE(v1.is_set_equal(v2));
  EXPECT_TRUE(v2.is_set_equal(v1));
}

TYPED_TEST(SmallVectorTest, IsSetEqualDifferentOrder) {
  int data1[] = {1, 2, 3};
  int data2[] = {3, 1, 2};
  typename TypeParam::template Vec<int> v1(data1, 3);
  typename TypeParam::template Vec<int> v2(data2, 3);

  EXPECT_TRUE(v1.is_set_equal(v2));
  EXPECT_TRUE(v2.is_set_equal(v1));
}

TYPED_TEST(SmallVectorTest, IsSetEqualDifferentSize) {
  int data1[] = {1, 2, 3};
  int data2[] = {1, 2};
  typename TypeParam::template Vec<int> v1(data1, 3);
  typename TypeParam::template Vec<int> v2(data2, 2);

  EXPECT_FALSE(v1.is_set_equal(v2));
  EXPECT_FALSE(v2.is_set_equal(v1));
}

TYPED_TEST(SmallVectorTest, IsSetEqualDifferentElements) {
  int data1[] = {1, 2, 3};
  int data2[] = {1, 2, 4};
  typename TypeParam::template Vec<int> v1(data1, 3);
  typename TypeParam::template Vec<int> v2(data2, 3);

  EXPECT_FALSE(v1.is_set_equal(v2));
}

TYPED_TEST(SmallVectorTest, IsSetEqualEmpty) {
  typename TypeParam::template Vec<int> v1;
  typename TypeParam::template Vec<int> v2;

  EXPECT_TRUE(v1.is_set_equal(v2));
}

TYPED_TEST(SmallVectorTest, IsSetEqualWithDuplicates) {
  int data1[] = {1, 1};
  int data2[] = {1, 2};
  typename TypeParam::template Vec<int> v1(data1, 2);
  typename TypeParam::template Vec<int> v2(data2, 2);

  EXPECT_FALSE(v1.is_set_equal(v2));
  EXPECT_FALSE(v2.is_set_equal(v1));
}

TYPED_TEST(SmallVectorTest, IsSetEqualWithDuplicatesSame) {
  int data1[] = {1, 1};
  int data2[] = {1};
  typename TypeParam::template Vec<int> v1(data1, 2);
  typename TypeParam::template Vec<int> v2(data2, 1);

  EXPECT_TRUE(v1.is_set_equal(v2));
  EXPECT_TRUE(v2.is_set_equal(v1));
}

//===----------------------------------------------------------------------===//
// contains with Comparator
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, ContainsWithComparator) {
  int data[] = {10, 20, 30};
  typename TypeParam::template Vec<int> v(data, 3);

  // Compare by tens digit
  auto same_tens = [](const int &a, const int &b) {
    return (a / 10) == (b / 10);
  };

  EXPECT_TRUE(v.contains(15, same_tens));  // 15/10 == 1, matches 10/10 == 1
  EXPECT_TRUE(v.contains(25, same_tens));  // 25/10 == 2, matches 20/10 == 2
  EXPECT_FALSE(v.contains(45, same_tens)); // 45/10 == 4, no match
}

TYPED_TEST(SmallVectorTest, ContainsPointerWithComparator) {
  int a = 100, b = 200, c = 300;
  int *data[] = {&a, &b, &c};
  typename TypeParam::template Vec<int *> v(data, 3);

  // Comparator that compares pointed-to values
  auto deref_comp = [](int *const &pa, int *const &pb) { return *pa == *pb; };

  int x = 200;
  int *px = &x;

  // Without comparator: comparing pointers (different addresses)
  EXPECT_FALSE(v.contains(px));

  // With comparator: comparing values (200 == 200)
  EXPECT_TRUE(v.contains(px, deref_comp));
}

TYPED_TEST(SmallVectorTest, ContainsWithCapturingComparator) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v(data, 3);

  // Capturing comparator: matches when a + offset == b. This requires the
  // template functor API; a plain function pointer cannot carry the capture.
  int offset = 10;
  auto shifted_eq = [offset](const int &a, const int &b) {
    return a + offset == b;
  };

  EXPECT_TRUE(v.contains(11, shifted_eq));  // 1 + 10 == 11
  EXPECT_TRUE(v.contains(13, shifted_eq));  // 3 + 10 == 13
  EXPECT_FALSE(v.contains(99, shifted_eq)); // no match
}

//===----------------------------------------------------------------------===//
// is_set_equal with Comparator
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, IsSetEqualWithComparator) {
  int data1[] = {10, 20, 30};
  int data2[] = {35, 15, 25}; // Same tens digits as data1, different order
  typename TypeParam::template Vec<int> v1(data1, 3);
  typename TypeParam::template Vec<int> v2(data2, 3);

  auto same_tens = [](const int &a, const int &b) {
    return (a / 10) == (b / 10);
  };

  // Without comparator: not equal
  EXPECT_FALSE(v1.is_set_equal(v2));

  // With comparator: equal (same tens digits)
  EXPECT_TRUE(v1.is_set_equal(v2, same_tens));
}

TYPED_TEST(SmallVectorTest, IsSetEqualPointerWithComparator) {
  int a1 = 100, b1 = 200, c1 = 300;
  int a2 = 100, b2 = 200, c2 = 300;
  int *data1[] = {&a1, &b1, &c1};
  int *data2[] = {&c2, &a2, &b2}; // Same values, different order and addresses
  typename TypeParam::template Vec<int *> v1(data1, 3);
  typename TypeParam::template Vec<int *> v2(data2, 3);

  auto deref_comp = [](int *const &pa, int *const &pb) { return *pa == *pb; };

  // Without comparator: not equal (different pointers)
  EXPECT_FALSE(v1.is_set_equal(v2));

  // With comparator: equal (same pointed-to values)
  EXPECT_TRUE(v1.is_set_equal(v2, deref_comp));
}

TYPED_TEST(SmallVectorTest, IsSetEqualWithCapturingComparator) {
  int data1[] = {1, 2, 3};
  int data2[] = {13, 11, 12}; // each element of data1 differs by offset
  typename TypeParam::template Vec<int> v1(data1, 3);
  typename TypeParam::template Vec<int> v2(data2, 3);

  // Capturing comparator: matches when the values differ by exactly offset.
  // is_set_equal invokes the comparator in both argument orders, so it must be
  // symmetric. This requires the template functor API; a plain function pointer
  // cannot carry the capture.
  int offset = 10;
  auto offset_eq = [offset](const int &a, const int &b) {
    int diff = a - b;
    return diff == offset || diff == -offset;
  };

  // Without comparator: not equal
  EXPECT_FALSE(v1.is_set_equal(v2));

  // With comparator: equal (each element differs by offset)
  EXPECT_TRUE(v1.is_set_equal(v2, offset_eq));
}

//===----------------------------------------------------------------------===//
// Indexing
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, IndexOperator) {
  int data[] = {10, 20, 30};
  typename TypeParam::template Vec<int> v(data, 3);

  EXPECT_EQ(v[0], 10);
  EXPECT_EQ(v[1], 20);
  EXPECT_EQ(v[2], 30);
}

TYPED_TEST(SmallVectorTest, IndexOperatorModify) {
  int data[] = {10, 20, 30};
  typename TypeParam::template Vec<int> v(data, 3);

  v[1] = 200;

  EXPECT_EQ(v[1], 200);
}

TYPED_TEST(SmallVectorTest, ConstIndexOperator) {
  int data[] = {10, 20, 30};
  const typename TypeParam::template Vec<int> v(data, 3);

  EXPECT_EQ(v[0], 10);
  EXPECT_EQ(v[1], 20);
  EXPECT_EQ(v[2], 30);
}

//===----------------------------------------------------------------------===//
// Iterators
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, BeginEnd) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v(data, 3);

  int *begin = v.begin();
  int *end = v.end();

  EXPECT_EQ(end - begin, 3);
  EXPECT_EQ(*begin, 1);
  EXPECT_EQ(*(end - 1), 3);
}

TYPED_TEST(SmallVectorTest, ConstBeginEnd) {
  int data[] = {1, 2, 3};
  const typename TypeParam::template Vec<int> v(data, 3);

  const int *begin = v.begin();
  const int *end = v.end();

  EXPECT_EQ(end - begin, 3);
  EXPECT_EQ(*begin, 1);
}

TYPED_TEST(SmallVectorTest, RangeBasedFor) {
  int data[] = {1, 2, 3, 4, 5};
  typename TypeParam::template Vec<int> v(data, 5);

  int sum = 0;
  for (int x : v)
    sum += x;

  EXPECT_EQ(sum, 15);
}

TYPED_TEST(SmallVectorTest, RangeBasedForModify) {
  int data[] = {1, 2, 3};
  typename TypeParam::template Vec<int> v(data, 3);

  for (int &x : v)
    x *= 2;

  EXPECT_EQ(v[0], 2);
  EXPECT_EQ(v[1], 4);
  EXPECT_EQ(v[2], 6);
}

TYPED_TEST(SmallVectorTest, RangeBasedForEmpty) {
  typename TypeParam::template Vec<int> v;

  int count = 0;
  for (int x : v) {
    (void)x;
    count++;
  }

  EXPECT_EQ(count, 0);
}

//===----------------------------------------------------------------------===//
// Edge Cases
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, EmptyVector) {
  typename TypeParam::template Vec<int> v;

  EXPECT_EQ(v.size(), 0u);
  EXPECT_EQ(v.begin(), v.end());
  EXPECT_FALSE(v.contains(0));
}

TYPED_TEST(SmallVectorTest, SingleElement) {
  typename TypeParam::template Vec<int> v;
  v.push_back(42);

  EXPECT_EQ(v.size(), 1u);
  EXPECT_EQ(v[0], 42);
  EXPECT_TRUE(v.contains(42));
  EXPECT_EQ(v.end() - v.begin(), 1);
}

//===----------------------------------------------------------------------===//
// Different Types
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, PointerType) {
  int a = 1, b = 2, c = 3;
  int *data[] = {&a, &b, &c};
  typename TypeParam::template Vec<int *> v(data, 3);

  EXPECT_EQ(v.size(), 3u);
  EXPECT_EQ(*v[0], 1);
  EXPECT_EQ(*v[1], 2);
  EXPECT_EQ(*v[2], 3);
}

TYPED_TEST(SmallVectorTest, SizeTType) {
  size_t data[] = {100, 200, 300};
  typename TypeParam::template Vec<size_t> v(data, 3);

  EXPECT_EQ(v[0], 100u);
  EXPECT_EQ(v[1], 200u);
  EXPECT_EQ(v[2], 300u);
}

//===----------------------------------------------------------------------===//
// Reserve
//===----------------------------------------------------------------------===//

TYPED_TEST(SmallVectorTest, Reserve) {
  typename TypeParam::template Vec<int> v;
  v.reserve(100);

  EXPECT_EQ(v.size(), 0u);

  // Push one element to get a valid data pointer
  v.push_back(0);
  const int *data_ptr = v.begin();

  // Should be able to push without reallocation
  for (int i = 1; i < 100; ++i)
    v.push_back(i);

  EXPECT_EQ(v.size(), 100u);
  EXPECT_EQ(v.begin(), data_ptr) << "Reallocation occurred despite reserve()";
  for (int i = 0; i < 100; ++i)
    EXPECT_EQ(v[i], i);
}

//===----------------------------------------------------------------------===//
// Non-trivial Types
//===----------------------------------------------------------------------===//

/// Element that is neither trivially copyable nor default-constructible and
/// counts its live instances.
struct Tracked {
  static int live;
  int value;

  explicit Tracked(int value) : value(value) { ++live; }
  Tracked(const Tracked &other) : value(other.value) { ++live; }
  Tracked(Tracked &&other) : value(other.value) {
    other.value = -1;
    ++live;
  }
  ~Tracked() { --live; }

  bool operator==(const Tracked &other) const { return value == other.value; }
};
int Tracked::live = 0;

static_assert(!std::is_trivially_copyable<Tracked>::value, "");
static_assert(!std::is_default_constructible<Tracked>::value, "");

TYPED_TEST(SmallVectorTest, NonTrivialDefaultConstruction) {
  using Vec = typename TypeParam::template Vec<Tracked>;
  static_assert(std::is_nothrow_default_constructible<Vec>::value, "");
  Vec v = {};
  EXPECT_TRUE(v.empty());
  EXPECT_EQ(Tracked::live, 0);
}

TYPED_TEST(SmallVectorTest, NonTrivialPushBackGrowth) {
  {
    typename TypeParam::template Vec<Tracked> v;

    for (int i = 0; i < 100; ++i)
      v.push_back(Tracked(i));

    EXPECT_EQ(v.size(), 100u);
    EXPECT_EQ(Tracked::live, 100);
    for (int i = 0; i < 100; ++i)
      EXPECT_EQ(v[i].value, i);
  }
  EXPECT_EQ(Tracked::live, 0);
}

TYPED_TEST(SmallVectorTest, NonTrivialPushBackOwnElement) {
  typename TypeParam::template Vec<Tracked> v;

  // Push a reference to an element across multiple resizes
  v.push_back(Tracked(42));
  for (int i = 0; i < 100; ++i)
    v.push_back(v[0]);

  EXPECT_EQ(v.size(), 101u);
  for (int i = 0; i <= 100; ++i)
    EXPECT_EQ(v[i].value, 42);
}

TYPED_TEST(SmallVectorTest, NonTrivialEmplaceBack) {
  typename TypeParam::template Vec<Tracked> v;

  for (int i = 0; i < 20; ++i)
    v.emplace_back(i);

  EXPECT_EQ(v.size(), 20u);
  EXPECT_EQ(Tracked::live, 20);
  for (int i = 0; i < 20; ++i)
    EXPECT_EQ(v[i].value, i);
}

TYPED_TEST(SmallVectorTest, NonTrivialClear) {
  typename TypeParam::template Vec<Tracked> v;
  for (int i = 0; i < 20; ++i)
    v.emplace_back(i);

  v.clear();

  EXPECT_TRUE(v.empty());
  EXPECT_EQ(Tracked::live, 0);

  // Should be able to add elements after clear
  v.emplace_back(7);
  EXPECT_EQ(v.size(), 1u);
  EXPECT_EQ(v[0].value, 7);
}

TYPED_TEST(SmallVectorTest, NonTrivialCopy) {
  {
    typename TypeParam::template Vec<Tracked> v1;
    for (int i = 0; i < 20; ++i)
      v1.emplace_back(i);

    typename TypeParam::template Vec<Tracked> v2(v1);
    typename TypeParam::template Vec<Tracked> v3;
    v3.emplace_back(99);
    v3 = v1;

    EXPECT_EQ(Tracked::live, 60);
    EXPECT_TRUE(v2.is_set_equal(v1));
    EXPECT_TRUE(v3.is_set_equal(v1));

    // Copies should be independent
    v2[0].value = 100;
    v3[0].value = 200;
    EXPECT_EQ(v1[0].value, 0);
  }
  EXPECT_EQ(Tracked::live, 0);
}

TYPED_TEST(SmallVectorTest, NonTrivialMove) {
  {
    typename TypeParam::template Vec<Tracked> v1;
    for (int i = 0; i < 20; ++i)
      v1.emplace_back(i);

    typename TypeParam::template Vec<Tracked> v2(std::move(v1));
    EXPECT_TRUE(v1.empty());
    EXPECT_EQ(v2.size(), 20u);
    EXPECT_EQ(Tracked::live, 20);

    typename TypeParam::template Vec<Tracked> v3;
    v3.emplace_back(99);
    v3 = std::move(v2);
    EXPECT_TRUE(v2.empty());
    EXPECT_EQ(v3.size(), 20u);
    EXPECT_EQ(Tracked::live, 20);
    for (int i = 0; i < 20; ++i)
      EXPECT_EQ(v3[i].value, i);

    // Moved-from vectors should be usable
    v1.emplace_back(1);
    v2.emplace_back(2);
    EXPECT_EQ(v1[0].value, 1);
    EXPECT_EQ(v2[0].value, 2);
  }
  EXPECT_EQ(Tracked::live, 0);
}

TYPED_TEST(SmallVectorTest, NonTrivialMoveSmall) {
  {
    typename TypeParam::template Vec<Tracked> v1;
    v1.emplace_back(1);

    typename TypeParam::template Vec<Tracked> v2(std::move(v1));
    EXPECT_TRUE(v1.empty());
    EXPECT_EQ(v2.size(), 1u);
    EXPECT_EQ(v2[0].value, 1);
    EXPECT_EQ(Tracked::live, 1);
  }
  EXPECT_EQ(Tracked::live, 0);
}

/// Element whose class-scope operator new hides the global ones.
struct OwnNew {
  int value;

  explicit OwnNew(int value) : value(value) {}
  OwnNew(const OwnNew &other) : value(other.value) {}

  static void *operator new(size_t size) { return malloc(size); }
  static void operator delete(void *ptr) { free(ptr); }
};

TYPED_TEST(SmallVectorTest, ClassScopeOperatorNew) {
  typename TypeParam::template Vec<OwnNew> v1;
  for (int i = 0; i < 20; ++i)
    v1.emplace_back(i);

  typename TypeParam::template Vec<OwnNew> v2(v1);
  EXPECT_EQ(v2.size(), 20u);
  for (int i = 0; i < 20; ++i)
    EXPECT_EQ(v2[i].value, i);
}

TYPED_TEST(SmallVectorTest, MoveOnlyType) {
  {
    typename TypeParam::template Vec<std::unique_ptr<Tracked>> v1;

    for (int i = 0; i < 50; ++i)
      v1.push_back(std::make_unique<Tracked>(i));
    for (int i = 50; i < 100; ++i)
      v1.emplace_back(new Tracked(i));

    typename TypeParam::template Vec<std::unique_ptr<Tracked>> v2(
        std::move(v1));
    EXPECT_TRUE(v1.empty());
    EXPECT_EQ(v2.size(), 100u);
    EXPECT_EQ(Tracked::live, 100);
    for (int i = 0; i < 100; ++i)
      EXPECT_EQ(v2[i]->value, i);

    v2.clear();
    EXPECT_EQ(Tracked::live, 0);
  }
  EXPECT_EQ(Tracked::live, 0);
}

} // namespace
