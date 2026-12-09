//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// <span>

// Check if `std::tuple` is a structural type.

#include <concepts>
#include <tuple>

template <auto>
struct Use {};

static_assert(std::same_as<Use<std::tuple<>{}>, Use<std::tuple<>{}>>);
static_assert(std::same_as<Use<std::tuple<int>{1}>, Use<std::tuple<int>{1}>>);
static_assert(std::same_as<Use<std::tuple<int, double>{1, 0.0}>, Use<std::tuple<int, double>{1, 0.0}>>);
