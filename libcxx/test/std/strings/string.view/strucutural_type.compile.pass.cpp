//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// <span>

// Check if `std::basic_string_view` is a structural type.

#include <concepts>
#include <string_view>

#include "nasty_string.h"
#include "test_macros.h"

#if TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE

template <auto>
struct Use {};

// Check that `std::basic_string_view` is a structural type when referencing the same string literal.

static_assert(std::same_as<Use<std::basic_string_view<char>{}>, Use<std::basic_string_view<char>{}>>);
constexpr char ch_str1[] = "zmt";
static_assert(std::same_as<Use<std::basic_string_view<char>{ch_str1}>, Use<std::basic_string_view<char>{ch_str1}>>);

#  ifndef TEST_HAS_NO_WIDE_CHARACTERS
static_assert(std::same_as<Use<std::basic_string_view<wchar_t>{}>, Use<std::basic_string_view<wchar_t>{}>>);
constexpr wchar_t wch_str1[] = L"zmt";
static_assert(
    std::same_as<Use<std::basic_string_view<wchar_t>{wch_str1}>, Use<std::basic_string_view<wchar_t>{wch_str1}>>);
#  endif

static_assert(std::same_as<Use<std::basic_string_view<nasty_char, nasty_char_traits>{}>,
                           Use<std::basic_string_view<nasty_char, nasty_char_traits>{}>>);
constexpr nasty_char nasty_str1[] = {nasty_char{'z'}, nasty_char{'m'}, nasty_char{'t'}, nasty_char{'\0'}};
static_assert(std::same_as<Use<std::basic_string_view<nasty_char, nasty_char_traits>{nasty_str1}>,
                           Use<std::basic_string_view<nasty_char, nasty_char_traits>{nasty_str1}>>);

// Check that `std::basic_string_view` is not a structural type when referencing different but equal string literals.

constexpr char ch_str2[] = "zmt";
static_assert(std::basic_string_view<char>{ch_str1} == std::basic_string_view<char>{ch_str2});
static_assert(!std::same_as<Use<std::basic_string_view<char>{ch_str1}>, Use<std::basic_string_view<char>{ch_str2}>>);

#  ifndef TEST_HAS_NO_WIDE_CHARACTERS
constexpr wchar_t wch_str2[] = L"zmt";
static_assert(std::basic_string_view<wchar_t>{wch_str1} == std::basic_string_view<wchar_t>{wch_str2});
static_assert(
    !std::same_as<Use<std::basic_string_view<wchar_t>{wch_str1}>, Use<std::basic_string_view<wchar_t>{wch_str2}>>);
#  endif

constexpr nasty_char nasty_str2[] = {nasty_char{'z'}, nasty_char{'m'}, nasty_char{'t'}, nasty_char{'\0'}};
static_assert(!std::same_as<Use<std::basic_string_view<nasty_char, nasty_char_traits>{nasty_str1}>,
                            Use<std::basic_string_view<nasty_char, nasty_char_traits>{nasty_str2}>>);

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
