//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++17

// <optional>

// Verify that [optional.comp.with.t] overloads short-circuit the constraint
// that the other operand is not a specialization of `std::optional` (LWG4072)
// before checking the underlying comparison expression.

#include <optional>
#include <type_traits>

#include "test_comparisons.h"
#include "test_macros.h"

#if TEST_STD_VER >= 26
#  define STATIC_ASSERT_OPTIONAL_CMP static_assert
#else
#  define STATIC_ASSERT_OPTIONAL_CMP LIBCPP_STATIC_ASSERT
#endif

enum class Tag {};

#define DEFINE_HARD_ERROR_OPS(OP)                                                                                      \
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>     \
  friend constexpr auto operator OP(const HardErrorOnClassCompare&, const T&) {                                        \
    static_assert(false, "must not instantiate");                                                                      \
    return false;                                                                                                      \
  }                                                                                                                    \
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>     \
  friend constexpr auto operator OP(const T&, const HardErrorOnClassCompare&) {                                        \
    static_assert(false, "must not instantiate");                                                                      \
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

STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorEqual<OptS, OptInt>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorEqual<OptInt, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorNotEqual<OptS, OptInt>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorNotEqual<OptInt, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorLessThan<OptS, OptInt>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorLessThan<OptInt, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorLessThanEqual<OptS, OptInt>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorLessThanEqual<OptInt, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorGreaterThan<OptS, OptInt>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorGreaterThan<OptInt, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorGreaterThanEqual<OptS, OptInt>);
STATIC_ASSERT_OPTIONAL_CMP(!HasOperatorGreaterThanEqual<OptInt, OptS>);

STATIC_ASSERT_OPTIONAL_CMP(HasOperatorEqual<OptS, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorNotEqual<OptS, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorLessThan<OptS, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorLessThanEqual<OptS, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorGreaterThan<OptS, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorGreaterThanEqual<OptS, OptS>);

STATIC_ASSERT_OPTIONAL_CMP(HasOperatorEqual<OptS, Tag>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorEqual<Tag, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorNotEqual<OptS, Tag>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorNotEqual<Tag, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorLessThan<OptS, Tag>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorLessThan<Tag, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorLessThanEqual<OptS, Tag>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorLessThanEqual<Tag, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorGreaterThan<OptS, Tag>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorGreaterThan<Tag, OptS>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorGreaterThanEqual<OptS, Tag>);
STATIC_ASSERT_OPTIONAL_CMP(HasOperatorGreaterThanEqual<Tag, OptS>);
