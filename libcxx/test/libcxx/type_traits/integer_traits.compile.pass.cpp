//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// This test requires variable templates
// ADDITIONAL_COMPILE_FLAGS: -Wno-c++14-extensions

#include <__type_traits/integer_traits.h>

#include "test_macros.h"

// [basic.fundamental]: the standard signed integer types.
static_assert(std::__is_standard_signed_integer_v<signed char>, "");
static_assert(std::__is_standard_signed_integer_v<short>, "");
static_assert(std::__is_standard_signed_integer_v<int>, "");
static_assert(std::__is_standard_signed_integer_v<long>, "");
static_assert(std::__is_standard_signed_integer_v<long long>, "");

// Character types and bool are integral but neither signed nor unsigned integer types.
static_assert(!std::__is_standard_signed_integer_v<char>, "");
static_assert(!std::__is_standard_signed_integer_v<wchar_t>, "");
static_assert(!std::__is_standard_signed_integer_v<char16_t>, "");
static_assert(!std::__is_standard_signed_integer_v<char32_t>, "");
static_assert(!std::__is_standard_signed_integer_v<bool>, "");
static_assert(!std::__is_standard_signed_integer_v<unsigned>, "");
static_assert(!std::__is_standard_signed_integer_v<const int>, "");
static_assert(!std::__is_standard_signed_integer_v<volatile signed char>, "");

static_assert(!std::__is_extended_signed_integer_v<signed char>, "");
static_assert(!std::__is_extended_signed_integer_v<short>, "");
static_assert(!std::__is_extended_signed_integer_v<int>, "");
static_assert(!std::__is_extended_signed_integer_v<long>, "");
static_assert(!std::__is_extended_signed_integer_v<long long>, "");
static_assert(!std::__is_extended_signed_integer_v<const long>, "");
static_assert(!std::__is_extended_signed_integer_v<char>, "");
static_assert(!std::__is_extended_signed_integer_v<bool>, "");
static_assert(!std::__is_extended_signed_integer_v<unsigned>, "");

static_assert(!std::__is_bit_precise_signed_integer_v<signed char>, "");
static_assert(!std::__is_bit_precise_signed_integer_v<int>, "");
static_assert(!std::__is_bit_precise_signed_integer_v<long long>, "");
static_assert(!std::__is_bit_precise_signed_integer_v<char>, "");
static_assert(!std::__is_bit_precise_signed_integer_v<bool>, "");
static_assert(!std::__is_bit_precise_signed_integer_v<unsigned>, "");

#ifndef TEST_HAS_NO_INT128
static_assert(std::__is_extended_signed_integer_v<__int128_t>, "");
static_assert(!std::__is_extended_signed_integer_v<__uint128_t>, "");
static_assert(!std::__is_bit_precise_signed_integer_v<__int128_t>, "");
#endif

#if TEST_HAS_BITINT
// _BitInt types are both extended and bit-precise; __int128 above is only extended.
static_assert(std::__is_extended_signed_integer_v<signed _BitInt(7)>, "");
static_assert(std::__is_extended_signed_integer_v<signed _BitInt(65)>, "");
static_assert(!std::__is_extended_signed_integer_v<unsigned _BitInt(7)>, "");

static_assert(std::__is_bit_precise_signed_integer_v<signed _BitInt(7)>, "");
static_assert(std::__is_bit_precise_signed_integer_v<signed _BitInt(65)>, "");
static_assert(!std::__is_bit_precise_signed_integer_v<unsigned _BitInt(7)>, "");
#endif

int main(int, char**) { return 0; }
