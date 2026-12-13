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

struct HardErrorOnClassCompare {
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator==(const HardErrorOnClassCompare&, const T&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator==(const T&, const HardErrorOnClassCompare&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator!=(const HardErrorOnClassCompare&, const T&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator!=(const T&, const HardErrorOnClassCompare&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator<(const HardErrorOnClassCompare&, const T&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator<(const T&, const HardErrorOnClassCompare&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator<=(const HardErrorOnClassCompare&, const T&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator<=(const T&, const HardErrorOnClassCompare&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator>(const HardErrorOnClassCompare&, const T&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator>(const T&, const HardErrorOnClassCompare&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator>=(const HardErrorOnClassCompare&, const T&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
  template <class T, std::enable_if_t<std::is_class_v<T> && !std::is_same_v<T, HardErrorOnClassCompare>, int> = 0>
  friend constexpr auto operator>=(const T&, const HardErrorOnClassCompare&) {
    static_assert(sizeof(T) == 0, "must not instantiate");
    return false;
  }
};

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
