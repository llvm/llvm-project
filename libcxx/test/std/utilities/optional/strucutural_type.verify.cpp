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

#include "test_macros.h"

#if TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE

template <auto>
struct Use {};

int i = 1;

struct StructuralType {
  int i;
} sto;

class NonStructuralType {
  [[maybe_unused]] int i;
} nsto;

// Check that `std::optional` is a structural type.

static_assert(std::same_as<Use<std::optional<int>{}>, Use<std::optional<int>{}>>);
static_assert(std::same_as<Use<std::optional<int>{1}>, Use<std::optional<int>{1}>>);

static_assert(std::same_as<Use<std::optional<StructuralType>{}>, Use<std::optional<StructuralType>{}>>);
static_assert(std::same_as<Use<std::optional<StructuralType>{StructuralType{}}>,
                           Use<std::optional<StructuralType>{StructuralType{}}>>);

// expected-error@+1 {{type 'std::optional<NonStructuralType>' of non-type template parameter is not a structural type}}
using Test01 = Use<std::optional<NonStructuralType>{}>;
// expected-error@+1 {{type 'std::optional<NonStructuralType>' of non-type template parameter is not a structural type}}
using Test02 = Use<std::optional<NonStructuralType>{NonStructuralType{}}>;

// Check that `std::optional` of reference types is a structural type.

static_assert(std::same_as<Use<std::optional<int&>{}>, Use<std::optional<int&>{}>>);
static_assert(std::same_as<Use<std::optional<int&>{i}>, Use<std::optional<int&>{i}>>);

static_assert(std::same_as<Use<std::optional<StructuralType&>{}>, Use<std::optional<StructuralType&>{}>>);
static_assert(std::same_as<Use<std::optional<StructuralType&>{sto}>, Use<std::optional<StructuralType&>{sto}>>);

static_assert(std::same_as<Use<std::optional<NonStructuralType&>{}>, Use<std::optional<NonStructuralType&>{}>>);
static_assert(std::same_as<Use<std::optional<NonStructuralType&>{nsto}>, Use<std::optional<NonStructuralType&>{nsto}>>);

#else

// expected-no-diagnostics

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
