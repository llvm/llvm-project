//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26
// UNSUPPORTED: libcpp-has-no-experimental-inplace-vector

// <inplace_vector>

#include <cstddef>
#include <inplace_vector>
#include <type_traits>

struct NonTrivialDtor {
  NonTrivialDtor()                                 = default;
  NonTrivialDtor(const NonTrivialDtor&)            = default;
  NonTrivialDtor(NonTrivialDtor&&)                 = default;
  NonTrivialDtor& operator=(const NonTrivialDtor&) = default;
  NonTrivialDtor& operator=(NonTrivialDtor&&)      = default;
  ~NonTrivialDtor() {}
};

struct NonTrivialCopyCtor {
  NonTrivialCopyCtor() = default;
  NonTrivialCopyCtor(const NonTrivialCopyCtor&) {}
  NonTrivialCopyCtor(NonTrivialCopyCtor&&)                 = default;
  NonTrivialCopyCtor& operator=(const NonTrivialCopyCtor&) = default;
  NonTrivialCopyCtor& operator=(NonTrivialCopyCtor&&)      = default;
  ~NonTrivialCopyCtor()                                    = default;
};

struct NonTrivialMoveCtor {
  NonTrivialMoveCtor()                          = default;
  NonTrivialMoveCtor(const NonTrivialMoveCtor&) = default;
  NonTrivialMoveCtor(NonTrivialMoveCtor&&) {}
  NonTrivialMoveCtor& operator=(const NonTrivialMoveCtor&) = default;
  NonTrivialMoveCtor& operator=(NonTrivialMoveCtor&&)      = default;
  ~NonTrivialMoveCtor()                                    = default;
};

struct NonTrivialCopyAssign {
  NonTrivialCopyAssign()                            = default;
  NonTrivialCopyAssign(const NonTrivialCopyAssign&) = default;
  NonTrivialCopyAssign(NonTrivialCopyAssign&&)      = default;
  NonTrivialCopyAssign& operator=(const NonTrivialCopyAssign&) { return *this; }
  NonTrivialCopyAssign& operator=(NonTrivialCopyAssign&&) = default;
  ~NonTrivialCopyAssign()                                 = default;
};

struct NonTrivialMoveAssign {
  NonTrivialMoveAssign()                                       = default;
  NonTrivialMoveAssign(const NonTrivialMoveAssign&)            = default;
  NonTrivialMoveAssign(NonTrivialMoveAssign&&)                 = default;
  NonTrivialMoveAssign& operator=(const NonTrivialMoveAssign&) = default;
  NonTrivialMoveAssign& operator=(NonTrivialMoveAssign&&) { return *this; }
  ~NonTrivialMoveAssign() = default;
};

struct MoveOnlyTrivial {
  MoveOnlyTrivial()                                  = default;
  MoveOnlyTrivial(const MoveOnlyTrivial&)            = delete;
  MoveOnlyTrivial(MoveOnlyTrivial&&)                 = default;
  MoveOnlyTrivial& operator=(const MoveOnlyTrivial&) = delete;
  MoveOnlyTrivial& operator=(MoveOnlyTrivial&&)      = default;
  ~MoveOnlyTrivial()                                 = default;
};

struct NonTrivialAll {
  NonTrivialAll() {}
  NonTrivialAll(const NonTrivialAll&) {}
  NonTrivialAll(NonTrivialAll&&) {}
  NonTrivialAll& operator=(const NonTrivialAll&) { return *this; }
  NonTrivialAll& operator=(NonTrivialAll&&) { return *this; }
  ~NonTrivialAll() {}
};

struct NoDefaultCtor {
  explicit NoDefaultCtor(int);
};

template <class T, std::size_t N>
constexpr bool nonzero_capacity() {
  using IV = std::inplace_vector<T, N>;

  if constexpr (std::is_trivially_copy_constructible_v<T>)
    static_assert(std::is_trivially_copy_constructible_v<IV>);
  if constexpr (std::is_trivially_move_constructible_v<T>)
    static_assert(std::is_trivially_move_constructible_v<IV>);
  if constexpr (std::is_trivially_destructible_v<T>) {
    static_assert(std::is_trivially_destructible_v<IV>);
    if constexpr (std::is_trivially_copy_constructible_v<T> && std::is_trivially_copy_assignable_v<T>)
      static_assert(std::is_trivially_copy_assignable_v<IV>);
    if constexpr (std::is_trivially_move_constructible_v<T> && std::is_trivially_move_assignable_v<T>)
      static_assert(std::is_trivially_move_assignable_v<IV>);
  }

  return true;
}

template <class T>
constexpr bool zero_capacity() {
  using IV = std::inplace_vector<T, 0>;

  static_assert(std::is_trivially_copyable_v<IV>);
  static_assert(std::is_empty_v<IV>);
  static_assert(std::is_trivially_default_constructible_v<IV>);

  return true;
}

static_assert(nonzero_capacity<int, 4>());
static_assert(nonzero_capacity<NonTrivialDtor, 4>());
static_assert(nonzero_capacity<NonTrivialCopyCtor, 4>());
static_assert(nonzero_capacity<NonTrivialMoveCtor, 4>());
static_assert(nonzero_capacity<NonTrivialCopyAssign, 4>());
static_assert(nonzero_capacity<NonTrivialMoveAssign, 4>());
static_assert(nonzero_capacity<MoveOnlyTrivial, 4>());

static_assert(nonzero_capacity<int, 1>());
static_assert(nonzero_capacity<NonTrivialDtor, 1>());
static_assert(nonzero_capacity<NonTrivialCopyCtor, 1>());
static_assert(nonzero_capacity<NonTrivialMoveCtor, 1>());
static_assert(nonzero_capacity<NonTrivialCopyAssign, 1>());
static_assert(nonzero_capacity<NonTrivialMoveAssign, 1>());
static_assert(nonzero_capacity<MoveOnlyTrivial, 1>());

static_assert(zero_capacity<int>());
static_assert(zero_capacity<NonTrivialDtor>());
static_assert(zero_capacity<NonTrivialCopyCtor>());
static_assert(zero_capacity<NonTrivialMoveCtor>());
static_assert(zero_capacity<NonTrivialCopyAssign>());
static_assert(zero_capacity<NonTrivialMoveAssign>());
static_assert(zero_capacity<MoveOnlyTrivial>());
static_assert(zero_capacity<NonTrivialAll>());
static_assert(zero_capacity<NoDefaultCtor>());
