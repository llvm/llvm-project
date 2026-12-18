//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//
// This test pins down the ABI of std::pair with respect to being "trivially copyable".
//

// This test doesn't work when the deprecated ABI to turn off pair triviality is enabled.
// See libcxx/test/libcxx/utilities/utility/pairs/pairs.pair/abi.non_trivial_copy_move.pass.cpp instead.
// UNSUPPORTED: libcpp-deprecated-abi-disable-pair-trivial-copy-ctor

#include <type_traits>
#include <utility>

#include "test_macros.h"

struct trivially_copyable {
  int arr[4];
};

struct trivially_copyable_no_copy_assignment {
  int arr[4];
  trivially_copyable_no_copy_assignment& operator=(const trivially_copyable_no_copy_assignment&) = delete;
};
static_assert(std::is_trivially_copyable<trivially_copyable_no_copy_assignment>::value, "");

struct trivially_copyable_no_move_assignment {
  int arr[4];
  trivially_copyable_no_move_assignment& operator=(const trivially_copyable_no_move_assignment&) = delete;
};
static_assert(std::is_trivially_copyable<trivially_copyable_no_move_assignment>::value, "");

struct trivially_copyable_no_construction {
  int arr[4];
  trivially_copyable_no_construction()                                                     = default;
  trivially_copyable_no_construction(const trivially_copyable_no_construction&)            = delete;
  trivially_copyable_no_construction& operator=(const trivially_copyable_no_construction&) = default;
};
static_assert(std::is_trivially_copyable<trivially_copyable_no_construction>::value, "");

static_assert(!std::is_trivially_copyable<std::pair<int&, int> >::value, "");
static_assert(!std::is_trivially_copyable<std::pair<int, int&> >::value, "");
static_assert(!std::is_trivially_copyable<std::pair<int&, int&> >::value, "");
static_assert(std::is_copy_assignable<std::pair<int&, int&> >::value, "");
static_assert(!std::is_trivially_copy_assignable<std::pair<int&, int&> >::value, "");
static_assert(!std::is_trivially_move_assignable<std::pair<int&, int&> >::value, "");

#if defined(_LIBCPP_ABI_TRIVIALLY_COPYABLE_PAIR) && TEST_STD_VER >= 20
static_assert(std::is_trivially_copyable<std::pair<int, int> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<int, char> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<char, int> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<std::pair<char, char>, int> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<trivially_copyable, int> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<volatile int, int> >::value, "");
#else
static_assert(!std::is_trivially_copyable<std::pair<int, int> >::value, "");
static_assert(!std::is_trivially_copyable<std::pair<int, char> >::value, "");
static_assert(!std::is_trivially_copyable<std::pair<char, int> >::value, "");
static_assert(!std::is_trivially_copyable<std::pair<std::pair<char, char>, int> >::value, "");
static_assert(!std::is_trivially_copyable<std::pair<trivially_copyable, int> >::value, "");
static_assert(!std::is_trivially_copyable<std::pair<volatile int, int> >::value, "");
#endif
#if TEST_STD_VER == 03 // Known ABI difference
static_assert(!std::is_trivially_copyable<std::pair<trivially_copyable_no_copy_assignment, int> >::value, "");
static_assert(!std::is_trivially_copyable<std::pair<trivially_copyable_no_move_assignment, int> >::value, "");
#else
static_assert(std::is_trivially_copyable<std::pair<trivially_copyable_no_copy_assignment, int> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<trivially_copyable_no_move_assignment, int> >::value, "");
#endif
#if defined(_LIBCPP_ABI_TRIVIALLY_COPYABLE_PAIR) && TEST_STD_VER >= 20
static_assert(std::is_trivially_copyable<std::pair<trivially_copyable_no_construction, int> >::value, "");
#else
static_assert(!std::is_trivially_copyable<std::pair<trivially_copyable_no_construction, int> >::value, "");
#endif

static_assert(std::is_trivially_copy_constructible<std::pair<int, int> >::value, "");
static_assert(std::is_trivially_move_constructible<std::pair<int, int> >::value, "");
#if defined(_LIBCPP_ABI_TRIVIALLY_COPYABLE_PAIR) && TEST_STD_VER >= 20
static_assert(std::is_trivially_copy_assignable<std::pair<int, int> >::value, "");
static_assert(std::is_trivially_move_assignable<std::pair<int, int> >::value, "");
#else
static_assert(!std::is_trivially_copy_assignable<std::pair<int, int> >::value, "");
static_assert(!std::is_trivially_move_assignable<std::pair<int, int> >::value, "");
#endif
static_assert(std::is_trivially_destructible<std::pair<int, int> >::value, "");

#if TEST_STD_VER >= 11
static_assert(!std::is_trivially_copyable<std::pair<int&&, int&&> >::value, "");

// Regression test: const trivially-copyable members stay trivially copyable
// (see https://github.com/llvm/llvm-project/pull/89652).
static_assert(std::is_trivially_copyable<std::pair<int, const int> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<const int, const int> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<int, const trivially_copyable> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<const trivially_copyable, int> >::value, "");
static_assert(!std::is_copy_assignable<std::pair<int, const trivially_copyable> >::value, "");
static_assert(!std::is_move_assignable<std::pair<int, const trivially_copyable> >::value, "");

// Regression test: member with non-const copy assignment must not hard-error
// (guards against the C++17 `__enable_if__` regression in PR #89652).
struct non_const_copy_assign {
  non_const_copy_assign& operator=(non_const_copy_assign&) { return *this; }
};
struct non_const_copy_assign_defaulted {
  int x;
  non_const_copy_assign_defaulted& operator=(non_const_copy_assign_defaulted&) = default;
};
struct non_const_copy_assign_deleted {
  int x;
  non_const_copy_assign_deleted& operator=(non_const_copy_assign_deleted&) = delete;
};
static_assert(!std::is_copy_assignable<std::pair<const int, non_const_copy_assign> >::value, "");
static_assert(!std::is_copy_assignable<std::pair<int, non_const_copy_assign> >::value, "");
static_assert(!std::is_copy_assignable<std::pair<int, non_const_copy_assign_defaulted> >::value, "");
static_assert(!std::is_copy_assignable<std::pair<int, non_const_copy_assign_deleted> >::value, "");

// FIXME: https://github.com/llvm/llvm-project/issues/38398
// Once pair declares a deleted copy assignment operator, Clang no longer treats these pairs as trivially copyable.
#  if defined(TEST_COMPILER_CLANG) && defined(_LIBCPP_ABI_TRIVIALLY_COPYABLE_PAIR) && TEST_STD_VER >= 20
static_assert(!std::is_trivially_copyable<std::pair<int, non_const_copy_assign_defaulted> >::value, "");
static_assert(!std::is_trivially_copyable<std::pair<int, non_const_copy_assign_deleted> >::value, "");
#  else
static_assert(std::is_trivially_copyable<std::pair<int, non_const_copy_assign_defaulted> >::value, "");
static_assert(std::is_trivially_copyable<std::pair<int, non_const_copy_assign_deleted> >::value, "");
#  endif
#endif

#if defined(_LIBCPP_ABI_TRIVIALLY_COPYABLE_PAIR) && TEST_STD_VER >= 20
static_assert(std::is_nothrow_copy_assignable_v<std::pair<int, int>>);
static_assert(std::is_nothrow_move_assignable_v<std::pair<int, int>>);

struct throwing_default_assign {
  int x;
  throwing_default_assign& operator=(const throwing_default_assign&) noexcept(false) = default;
};
static_assert(!std::is_nothrow_copy_assignable_v<std::pair<throwing_default_assign, int>>);

struct move_only_trivial {
  int x;
  constexpr move_only_trivial(int v = 0) : x(v) {}
  move_only_trivial(const move_only_trivial&)            = delete;
  move_only_trivial& operator=(const move_only_trivial&) = delete;
  move_only_trivial(move_only_trivial&&)                 = default;
  move_only_trivial& operator=(move_only_trivial&&)      = default;
};
static_assert(std::is_trivially_copyable_v<std::pair<move_only_trivial, int>>);
static_assert(!std::is_copy_assignable_v<std::pair<move_only_trivial, int>>);
static_assert(std::is_trivially_move_assignable_v<std::pair<move_only_trivial, int>>);

struct copy_only_trivial {
  int x;
  constexpr copy_only_trivial(int v = 0) : x(v) {}
  copy_only_trivial(const copy_only_trivial&)            = default;
  copy_only_trivial& operator=(const copy_only_trivial&) = default;
  copy_only_trivial& operator=(copy_only_trivial&&)      = delete;
};
static_assert(std::is_trivially_copyable_v<std::pair<copy_only_trivial, int>>);
static_assert(std::is_trivially_copy_assignable_v<std::pair<copy_only_trivial, int>>);
static_assert(std::is_trivially_move_assignable_v<std::pair<copy_only_trivial, int>>);

struct nontrivial_copy_assign {
  int x;
  constexpr nontrivial_copy_assign(int v = 0) : x(v) {}
  constexpr nontrivial_copy_assign(const nontrivial_copy_assign&) = default;
  constexpr nontrivial_copy_assign& operator=(const nontrivial_copy_assign& o) {
    x = o.x;
    return *this;
  }
};

struct trivial_copy_nontrivial_move {
  int x;
  constexpr trivial_copy_nontrivial_move(int v = 0) : x(v) {}
  trivial_copy_nontrivial_move(const trivial_copy_nontrivial_move&)            = default;
  trivial_copy_nontrivial_move& operator=(const trivial_copy_nontrivial_move&) = default;
  constexpr trivial_copy_nontrivial_move& operator=(trivial_copy_nontrivial_move&& o) {
    x = o.x;
    return *this;
  }
};
static_assert(std::is_trivially_copy_assignable_v<std::pair<trivial_copy_nontrivial_move, int>>);
static_assert(!std::is_trivially_move_assignable_v<std::pair<trivial_copy_nontrivial_move, int>>);
static_assert(!std::is_trivially_copyable_v<std::pair<trivial_copy_nontrivial_move, int>>);

struct nontrivial_copy_trivial_move {
  int x;
  constexpr nontrivial_copy_trivial_move(int v = 0) : x(v) {}
  nontrivial_copy_trivial_move(const nontrivial_copy_trivial_move&) = default;
  constexpr nontrivial_copy_trivial_move& operator=(const nontrivial_copy_trivial_move& o) {
    x = o.x;
    return *this;
  }
  nontrivial_copy_trivial_move(nontrivial_copy_trivial_move&&)            = default;
  nontrivial_copy_trivial_move& operator=(nontrivial_copy_trivial_move&&) = default;
};
static_assert(!std::is_trivially_copy_assignable_v<std::pair<nontrivial_copy_trivial_move, int>>);
static_assert(std::is_trivially_move_assignable_v<std::pair<nontrivial_copy_trivial_move, int>>);
static_assert(!std::is_trivially_copyable_v<std::pair<nontrivial_copy_trivial_move, int>>);

struct nontrivial_dtor {
  int x;
  ~nontrivial_dtor() {}
  nontrivial_dtor(const nontrivial_dtor&)            = default;
  nontrivial_dtor& operator=(const nontrivial_dtor&) = default;
};
static_assert(!std::is_trivially_copyable_v<std::pair<nontrivial_dtor, int>>);
static_assert(std::is_trivially_copy_assignable_v<std::pair<nontrivial_dtor, int>>);
static_assert(std::is_trivially_move_assignable_v<std::pair<nontrivial_dtor, int>>);

constexpr bool test_constexpr_and_braced_assign() {
  std::pair<int, int> p{1, 2};
  std::pair<int, int> q{3, 4};
  p = q;
  if (p.first != 3 || p.second != 4)
    return false;
  p = std::move(q);
  p = {};
  if (p.first != 0 || p.second != 0)
    return false;
  p = {5, 6};
  if (p.first != 5 || p.second != 6)
    return false;

  // Regression check: braced assignment on non-trivial, mixed, move-only, and
  // copy-only pairs (avoids ambiguity with inactive `__nat` overloads).
  std::pair<nontrivial_copy_assign, int> nt{{1}, 2};
  nt = {};
  if (nt.first.x != 0 || nt.second != 0)
    return false;

  std::pair<trivial_copy_nontrivial_move, int> tcnm{{1}, 2};
  tcnm = {};
  if (tcnm.first.x != 0 || tcnm.second != 0)
    return false;

  std::pair<nontrivial_copy_trivial_move, int> nctm{{1}, 2};
  nctm = {};
  if (nctm.first.x != 0 || nctm.second != 0)
    return false;

  std::pair<move_only_trivial, int> mo{move_only_trivial{1}, 2};
  mo = std::pair<move_only_trivial, int>{move_only_trivial{3}, 4};
  if (mo.first.x != 3 || mo.second != 4)
    return false;
  mo = {};
  if (mo.first.x != 0 || mo.second != 0)
    return false;

  std::pair<copy_only_trivial, int> co{{1}, 2};
  std::pair<copy_only_trivial, int> co2{{7}, 8};
  co = std::move(co2);
  if (co.first.x != 7 || co.second != 8)
    return false;
  co = {};
  return co.first.x == 0 && co.second == 0;
}
static_assert(test_constexpr_and_braced_assign());
#endif
