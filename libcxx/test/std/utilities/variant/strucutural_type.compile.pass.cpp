//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// <span>

// Check if `std::variant` is a structural type.

#include <concepts>
#include <variant>

#include "test_macros.h"

#if TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE

template <auto>
struct Use {};

static_assert(std::same_as<Use<std::variant<int>{1}>, Use<std::variant<int>{1}>>);
static_assert(std::same_as<Use<std::variant<int, double>{1}>, Use<std::variant<int, double>{1}>>);
static_assert(std::same_as<Use<std::variant<int, double>{1.0}>, Use<std::variant<int, double>{1.0}>>);

struct StructuralTrivialDestructorType {
  int i;
  ~StructuralTrivialDestructorType() = default;
};
static_assert(std::is_trivially_destructible_v<StructuralTrivialDestructorType>);

struct StructuralNonTrivialDestructorType {
  int i;
  ~StructuralNonTrivialDestructorType() {}
};
static_assert(!std::is_trivially_destructible_v<StructuralNonTrivialDestructorType>);

struct StructuralDeletedDestructorType {
  int i;
  ~StructuralDeletedDestructorType() = delete;
};
static_assert(!std::is_destructible_v<StructuralDeletedDestructorType>);

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
