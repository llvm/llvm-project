//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// <span>

// Check if `std::optional` is a structural type.

#include <concepts>
#include <optional>

template <auto>
struct Use {};

static_assert(std::same_as<Use<std::optional<int>{1}>, Use<std::optional<int>{1}>>);
int i = 1;
static_assert(std::same_as<Use<std::optional<int&>{i}>, Use<std::optional<int&>{i}>>);
