//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14, c++17

#include <__utility/pass_efficiently.h>
#include <type_traits>

template <class... Args>
inline constexpr bool can_call_v = requires { std::__pass_efficiently(std::declval<Args>()...); };

struct S {};

static_assert(can_call_v<S>);
static_assert(!can_call_v<S&>);
static_assert(can_call_v<S&&>);

static_assert(std::is_same_v<decltype(std::__pass_efficiently(S{})), S&&>);

struct Large {
  char arr[64];
};

// Large structs should be passed by reference, so __pass_efficiently returns a reference_wrapper style type
static_assert(!std::is_same_v<decltype(std::__pass_efficiently(Large{})), S&&>);
