//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26
// REQUIRES: clang-24

// <span>

// Check if `std::span` is a structural type.

#include <concepts>
#include <span>

static_assert(std::same_as<std::span<int>, std::span<int>>);
static_assert(std::same_as<std::span<int, 94>, std::span<int, 94>>);

template <auto>
struct Use {};

static int arr[94];

static_assert(std::same_as<Use<std::span<int>{arr}>, Use<std::span<int>{arr}>>);
static_assert(std::same_as<Use<std::span<int, 94>{arr}>, Use<std::span<int, 94>{arr}>>);
