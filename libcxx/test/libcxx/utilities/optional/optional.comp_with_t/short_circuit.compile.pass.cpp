//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++17

// <optional>

// Verify that [optional.comp.with.t] overloads short-circuit the
// `!__is_std_optional_v` constraint (LWG4072) before substituting the
// underlying comparison expression.

#include <optional>
#include <type_traits>

#include "test_comparisons.h"

enum class Tag {};

#define DEFINE_HARD_ERROR_OPS(OP)                                                                                      \
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>     \
  friend constexpr auto operator OP(const HardErrorOnClassCompare&, const T&) {                                        \
    static_assert(sizeof(T) == 0, "must not instantiate");                                                             \
    return false;                                                                                                      \
  }                                                                                                                    \
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>     \
  friend constexpr auto operator OP(const T&, const HardErrorOnClassCompare&) {                                        \
    static_assert(sizeof(T) == 0, "must not instantiate");                                                             \
    return false;                                                                                                      \
  }                                                                                                                    \
  friend constexpr bool operator OP(const HardErrorOnClassCompare&, const HardErrorOnClassCompare&) { return true; }   \
  friend constexpr bool operator OP(const HardErrorOnClassCompare&, Tag) { return true; }                              \
  friend constexpr bool operator OP(Tag, const HardErrorOnClassCompare&) { return true; }

struct HardErrorOnClassCompare {
  DEFINE_HARD_ERROR_OPS(==)
  DEFINE_HARD_ERROR_OPS(!=)
  DEFINE_HARD_ERROR_OPS(<)
  DEFINE_HARD_ERROR_OPS(<=)
  DEFINE_HARD_ERROR_OPS(>)
  DEFINE_HARD_ERROR_OPS(>=)
};

#undef DEFINE_HARD_ERROR_OPS

using OptS   = std::optional<HardErrorOnClassCompare>;
using OptInt = std::optional<int>;

static_assert(!HasOperatorEqual<OptS, OptInt>);
static_assert(!HasOperatorEqual<OptInt, OptS>);
static_assert(!HasOperatorNotEqual<OptS, OptInt>);
static_assert(!HasOperatorNotEqual<OptInt, OptS>);
static_assert(!HasOperatorLessThan<OptS, OptInt>);
static_assert(!HasOperatorLessThan<OptInt, OptS>);
static_assert(!HasOperatorLessThanEqual<OptS, OptInt>);
static_assert(!HasOperatorLessThanEqual<OptInt, OptS>);
static_assert(!HasOperatorGreaterThan<OptS, OptInt>);
static_assert(!HasOperatorGreaterThan<OptInt, OptS>);
static_assert(!HasOperatorGreaterThanEqual<OptS, OptInt>);
static_assert(!HasOperatorGreaterThanEqual<OptInt, OptS>);

static_assert(HasOperatorEqual<OptS, OptS>);
static_assert(HasOperatorNotEqual<OptS, OptS>);
static_assert(HasOperatorLessThan<OptS, OptS>);
static_assert(HasOperatorLessThanEqual<OptS, OptS>);
static_assert(HasOperatorGreaterThan<OptS, OptS>);
static_assert(HasOperatorGreaterThanEqual<OptS, OptS>);

static_assert(HasOperatorEqual<OptS, Tag>);
static_assert(HasOperatorEqual<Tag, OptS>);
static_assert(HasOperatorNotEqual<OptS, Tag>);
static_assert(HasOperatorNotEqual<Tag, OptS>);
static_assert(HasOperatorLessThan<OptS, Tag>);
static_assert(HasOperatorLessThan<Tag, OptS>);
static_assert(HasOperatorLessThanEqual<OptS, Tag>);
static_assert(HasOperatorLessThanEqual<Tag, OptS>);
static_assert(HasOperatorGreaterThan<OptS, Tag>);
static_assert(HasOperatorGreaterThan<Tag, OptS>);
static_assert(HasOperatorGreaterThanEqual<OptS, Tag>);
static_assert(HasOperatorGreaterThanEqual<Tag, OptS>);
