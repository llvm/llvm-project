//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14

// <variant>

// Exercise std::variant across the leaf/branch and multi-level boundaries of
// libc++'s 8-ary `__variant_detail::__union` storage (N = 8, 9, 17, 64, 65,
// 134), including value categories, non-trivial/immovable/const/over-aligned
// alternatives, layout and triviality traits, visitation, comparisons, and
// valueless-by-exception handling.

#include <cassert>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <type_traits>
#include <utility>
#include <variant>

#include "test_macros.h"

#if TEST_STD_VER >= 20
#  include <compare>
#endif

template <std::size_t I>
struct Alt {
  int value = static_cast<int>(I);

  constexpr Alt() = default;
  constexpr explicit Alt(int v) : value(v) {}
  constexpr Alt(std::initializer_list<int> il, int scale) : value(static_cast<int>(il.size()) * scale) {}

  friend constexpr bool operator==(const Alt& a, const Alt& b) { return a.value == b.value; }
  friend constexpr bool operator!=(const Alt& a, const Alt& b) { return a.value != b.value; }
  friend constexpr bool operator<(const Alt& a, const Alt& b) { return a.value < b.value; }
#if TEST_STD_VER >= 20
  friend constexpr std::strong_ordering operator<=>(const Alt& a, const Alt& b) { return a.value <=> b.value; }
#endif
};

template <std::size_t I>
struct NonTrivialAlt {
  int value  = static_cast<int>(I);
  int* dtors = nullptr;

  TEST_CONSTEXPR_CXX20 NonTrivialAlt() = default;
  TEST_CONSTEXPR_CXX20 explicit NonTrivialAlt(int v, int* d = nullptr) : value(v), dtors(d) {}
  TEST_CONSTEXPR_CXX20 NonTrivialAlt(const NonTrivialAlt& other) : value(other.value), dtors(other.dtors) {}
  TEST_CONSTEXPR_CXX20 NonTrivialAlt(NonTrivialAlt&& other) noexcept : value(other.value), dtors(other.dtors) {
    other.value = -1;
  }
  TEST_CONSTEXPR_CXX20 NonTrivialAlt& operator=(const NonTrivialAlt& other) {
    value = other.value;
    dtors = other.dtors;
    return *this;
  }
  TEST_CONSTEXPR_CXX20 NonTrivialAlt& operator=(NonTrivialAlt&& other) noexcept {
    value       = other.value;
    dtors       = other.dtors;
    other.value = -1;
    return *this;
  }
  TEST_CONSTEXPR_CXX20 ~NonTrivialAlt() {
    if (dtors)
      ++(*dtors);
  }
};

struct Immovable {
  int a;
  int b;
  constexpr Immovable(int x, int y) : a(x), b(y) {}
  Immovable(const Immovable&)            = delete;
  Immovable(Immovable&&)                 = delete;
  Immovable& operator=(const Immovable&) = delete;
  Immovable& operator=(Immovable&&)      = delete;
};

struct alignas(64) OverAligned {
  char c;
};

struct Odd5 {
  char bytes[5];
};

template <template <std::size_t> class Elem, class Seq>
struct MakeVariant;

template <template <std::size_t> class Elem, std::size_t... Is>
struct MakeVariant<Elem, std::index_sequence<Is...>> {
  using type = std::variant<Elem<Is>...>;
};

template <template <std::size_t> class Elem, std::size_t N>
using make_variant_t = typename MakeVariant<Elem, std::make_index_sequence<N>>::type;

template <class V, std::size_t I>
constexpr void check_trivial_index() {
  using Expected = Alt<I>;
  static_assert(std::is_same_v<std::variant_alternative_t<I, V>, Expected>);

  V v(std::in_place_index<I>, static_cast<int>(I) + 100);
  const V& cv = v;
  assert(v.index() == I);
  assert(std::holds_alternative<Expected>(v));

  static_assert(std::is_same_v<decltype(std::get<I>(v)), Expected&>);
  static_assert(std::is_same_v<decltype(std::get<I>(cv)), const Expected&>);
  static_assert(std::is_same_v<decltype(std::get<I>(std::move(v))), Expected&&>);
  static_assert(std::is_same_v<decltype(std::get<I>(std::move(cv))), const Expected&&>);

  assert(std::get<I>(v).value == static_cast<int>(I) + 100);
  assert(std::get<I>(cv).value == static_cast<int>(I) + 100);
  assert(std::get<Expected>(v).value == static_cast<int>(I) + 100);
  assert(std::get_if<I>(&v) == &std::get<I>(v));
  assert(std::get<I>(std::move(cv)).value == static_cast<int>(I) + 100);
  assert(std::get<I>(std::move(v)).value == static_cast<int>(I) + 100);

  V v_il(std::in_place_type<Expected>, {1, 2, 3}, 10);
  assert(v_il.index() == I);
  assert(std::get<I>(v_il).value == 30);

  V copy(v);
  assert(copy == v);
  assert(std::get<I>(copy).value == static_cast<int>(I) + 100);
}

template <class V, std::size_t... Is>
constexpr void check_trivial_indices(std::index_sequence<Is...>) {
  (check_trivial_index<V, Is>(), ...);
}

template <std::size_t N, std::size_t... ProbeIs>
constexpr void test_trivial_size() {
  using V = make_variant_t<Alt, N>;
  static_assert(std::variant_size_v<V> == N);
  static_assert(std::is_trivially_copyable_v<V>);
  static_assert(std::is_trivially_copy_constructible_v<V>);
  static_assert(std::is_trivially_move_constructible_v<V>);
  static_assert(std::is_trivially_copy_assignable_v<V>);
  static_assert(std::is_trivially_move_assignable_v<V>);
  static_assert(std::is_trivially_destructible_v<V>);
  static_assert(sizeof(V) == sizeof(std::variant<Alt<0>>));
  static_assert(alignof(V) == alignof(std::variant<Alt<0>>));

  check_trivial_indices<V>(std::index_sequence<ProbeIs...>{});

  V first(std::in_place_index<0>, 7);
  V last(std::in_place_index<N - 1>, 99);
  assert(first < last);
  assert(!(last < first));
  assert(first != last);
#if TEST_STD_VER >= 20
  assert((first <=> last) == std::strong_ordering::less);
  assert((last <=> first) == std::strong_ordering::greater);
  assert((last <=> last) == std::strong_ordering::equal);
#endif

  int visited = std::visit([](const auto& x) { return x.value; }, last);
  assert(visited == 99);
}

constexpr bool test_trivial() {
  // Leaf maximum (8), first branch (9), uneven 1-level (17), full 1-level (64),
  // first 2-level branch (65), 2-level branch (134), and past the 8-bit index
  // boundary under _LIBCPP_ABI_VARIANT_INDEX_TYPE_OPTIMIZATION (257).
  test_trivial_size<8, 0, 1, 2, 3, 4, 5, 6, 7>();
  test_trivial_size<9, 0, 1, 2, 3, 4, 5, 6, 7, 8>();
  test_trivial_size<17, 0, 1, 2, 4, 6, 8, 10, 12, 14, 15, 16>();
  test_trivial_size<64, 0, 7, 8, 15, 16, 24, 31, 32, 40, 48, 55, 56, 63>();
  test_trivial_size<65, 0, 8, 16, 32, 55, 56, 57, 63, 64>();
  test_trivial_size<134, 0, 15, 16, 32, 33, 66, 67, 100, 117, 132, 133>();
  test_trivial_size<257, 0, 31, 32, 128, 254, 255, 256>();
  return true;
}

TEST_CONSTEXPR_CXX20 bool test_non_trivial() {
  using V = make_variant_t<NonTrivialAlt, 70>;
  static_assert(!std::is_trivially_copyable_v<V>);
  static_assert(!std::is_trivially_destructible_v<V>);

  int dtors        = 0;
  int before_leave = 0;
  {
    V a(std::in_place_index<0>, 11, &dtors);
    assert(std::get<0>(a).value == 11);

    a.emplace<8>(22, &dtors);
    assert(dtors == 1);
    assert(a.index() == 8 && std::get<8>(a).value == 22);

    a.emplace<69>(33, &dtors);
    assert(dtors == 2);
    assert(a.index() == 69 && std::get<69>(a).value == 33);

    V b(a);
    assert(b.index() == 69 && std::get<69>(b).value == 33);

    V c(std::move(b));
    assert(c.index() == 69 && std::get<69>(c).value == 33);
    assert(b.index() == 69 && std::get<69>(b).value == -1);

    V d(std::in_place_index<35>, 44, &dtors);
    a = d;
    assert(a.index() == 35 && std::get<35>(a).value == 44);

    a.swap(c);
    assert(a.index() == 69 && std::get<69>(a).value == 33);
    assert(c.index() == 35 && std::get<35>(c).value == 44);

    a = std::move(c);
    assert(a.index() == 35 && std::get<35>(a).value == 44);
    assert(std::visit([](const auto& x) { return x.value; }, a) == 44);
    before_leave = dtors;
  }
  assert(dtors == before_leave + 4);
  return true;
}

constexpr bool test_special_alternatives() {
  // Immovable alternative in the last bucket (index 9 of 10).
  using VImm = std::variant<int, int, int, int, int, int, int, int, int, Immovable>;
  static_assert(!std::is_copy_constructible_v<VImm>);
  static_assert(!std::is_move_constructible_v<VImm>);
  VImm vi(std::in_place_index<9>, 3, 4);
  assert(vi.index() == 9);
  assert(std::get<9>(vi).a == 3 && std::get<9>(vi).b == 4);

  // const-qualified alternative beyond the 8-element leaf boundary.
  using VConst = std::variant<int, int, int, int, int, int, int, int, const int, double>;
  static_assert(!std::is_copy_assignable_v<VConst>);
  VConst vc(std::in_place_index<8>, 55);
  assert(std::get<8>(vc) == 55);

  // Mixed alignment and odd sizes preserve exact layout vs a small variant.
  using VAlign = std::variant<char, char, char, char, char, char, char, char, Odd5, int, OverAligned>;
  static_assert(sizeof(VAlign) == sizeof(std::variant<char, Odd5, int, OverAligned>));
  static_assert(alignof(VAlign) == alignof(std::variant<char, Odd5, int, OverAligned>));
  static_assert(alignof(VAlign) == 64);

  using VOdd = std::variant<char, char, char, char, char, char, char, char, Odd5, int>;
  static_assert(sizeof(VOdd) == sizeof(std::variant<char, Odd5, int>));
  static_assert(alignof(VOdd) == alignof(std::variant<char, Odd5, int>));

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
struct ThrowingMove {
  ThrowingMove() = default;
  ThrowingMove(ThrowingMove&&) { throw 1; }
  ThrowingMove& operator=(ThrowingMove&&) = default;
};

void test_valueless() {
  using V = std::variant<int, int, int, int, int, int, int, int, int, int, ThrowingMove>;
  V v(std::in_place_index<9>, 77);
  try {
    v = ThrowingMove{};
    assert(false);
  } catch (int) {
  }
  assert(v.valueless_by_exception());
  assert(v.index() == std::variant_npos);
  v.emplace<8>(88);
  assert(!v.valueless_by_exception());
  assert(std::get<8>(v) == 88);
}
#endif

void test_hash() {
  using V = std::
      variant<char, short, int, long, long long, unsigned char, unsigned short, unsigned int, unsigned long, double>;
  V a(std::in_place_index<9>, 3.5);
  V b(std::in_place_index<9>, 3.5);
  assert(std::hash<V>{}(a) == std::hash<V>{}(b));
}

int main(int, char**) {
  assert(test_trivial());
  static_assert(test_trivial());

  assert(test_non_trivial());
#if TEST_STD_VER >= 20
  static_assert(test_non_trivial());
#endif

  assert(test_special_alternatives());
  static_assert(test_special_alternatives());

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_valueless();
#endif
  test_hash();

  return 0;
}
