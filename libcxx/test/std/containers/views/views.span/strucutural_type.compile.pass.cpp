//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// <span>

// Check if `std::span` is a structural type.

#include <concepts>
#include <span>

#include "test_macros.h"

#if TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE

template <auto>
struct Use {};

static int arr[94];

static_assert(std::same_as<Use<std::span<int>{arr}>, Use<std::span<int>{arr}>>);
static_assert(std::same_as<Use<std::span<int, 94>{arr}>, Use<std::span<int, 94>{arr}>>);

static int arr2[82];

static_assert(!std::same_as<Use<std::span<int>{arr}>, Use<std::span<int>{arr2}>>);

static int arr3[94];

static_assert(!std::same_as<Use<std::span<int>{arr}>, Use<std::span<int>{arr3}>>);
static_assert(!std::same_as<Use<std::span<int, 94>{arr}>, Use<std::span<int, 94>{arr3}>>);

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
