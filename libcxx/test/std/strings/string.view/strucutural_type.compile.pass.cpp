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

#include "test_macros.h"

#if TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE

template <auto>
struct Use {};

static_assert(std::same_as<Use<std::basic_string_view<char>{}>, Use<std::basic_string_view<char>{}>>);
constexpr char cstr[] = "zmt";
static_assert(std::same_as<Use<std::basic_string_view<char>{cstr}>, Use<std::basic_string_view<char>{cstr}>>);

#  ifndef TEST_HAS_NO_WIDE_CHARACTERS
static_assert(std::same_as<Use<std::basic_string_view<wchar_t>{}>, Use<std::basic_string_view<wchar_t>{}>>);
constexpr wchar_t wcstr[] = L"zmt";
static_assert(std::same_as<Use<std::basic_string_view<wchar_t>{wcstr}>, Use<std::basic_string_view<wchar_t>{wcstr}>>);
#  endif

constexpr char cstr2[] = "zmt";
static_assert(std::basic_string_view<char>{cstr} == std::basic_string_view<char>{cstr2});
static_assert(!std::same_as<Use<std::basic_string_view<char>{cstr}>, Use<std::basic_string_view<char>{cstr2}>>);

#  ifndef TEST_HAS_NO_WIDE_CHARACTERS
constexpr wchar_t wcstr2[] = L"zmt";
static_assert(std::basic_string_view<wchar_t>{wcstr} == std::basic_string_view<wchar_t>{wcstr2});
static_assert(!std::same_as<Use<std::basic_string_view<wchar_t>{wcstr}>, Use<std::basic_string_view<wchar_t>{wcstr2}>>);
#  endif

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
