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

#include "test_macros.h"

#if TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE

template <auto>
struct Use {};

static_assert(std::same_as<Use<std::tuple<>{}>, Use<std::tuple<>{}>>);
static_assert(std::same_as<Use<std::tuple<int>{1}>, Use<std::tuple<int>{1}>>);
static_assert(std::same_as<Use<std::tuple<int, double>{1, 0.0}>, Use<std::tuple<int, double>{1, 0.0}>>);

struct StructuralType {
  int i;
};

static_assert(
    std::same_as<Use<std::tuple<StructuralType>{StructuralType{}}>, Use<std::tuple<StructuralType>{StructuralType{}}>>);
static_assert(std::same_as<Use<std::tuple<StructuralType, StructuralType>{StructuralType{}, StructuralType{}}>,
                           Use<std::tuple<StructuralType, StructuralType>{StructuralType{}, StructuralType{}}>>);
static_assert(std::same_as<Use<std::tuple<std::tuple<StructuralType>, StructuralType>{
                               std::tuple<StructuralType>{StructuralType{}}, StructuralType{}}>,
                           Use<std::tuple<std::tuple<StructuralType>, StructuralType>{
                               std::tuple<StructuralType>{StructuralType{}}, StructuralType{}}>>);

struct EmptyType {};

static_assert(std::same_as<Use<std::tuple<EmptyType>{EmptyType{}}>, Use<std::tuple<EmptyType>{EmptyType{}}>>);

class NonStructuralType {
  [[maybe_unused]] int i;
};

// expected-error@+1 {{std::tuple<NonStructuralType>' of non-type template parameter is not a structural type}}
using Test01 = Use<std::tuple<NonStructuralType>{}>;
// expected-error@+1 {{std::tuple<NonStructuralType>' of non-type template parameter is not a structural type}}
using Test02 = Use<std::tuple<NonStructuralType>{NonStructuralType{}}>;
// expected-error@+1 {{std::tuple<StructuralType, NonStructuralType>' of non-type template parameter is not a structural type}}
using Test03 = Use<std::tuple<StructuralType, NonStructuralType>{StructuralType{}, NonStructuralType{}}>;
// expected-error@+1 {{type 'std::tuple<std::tuple<NonStructuralType>, StructuralType>' of non-type template parameter is not a structural type}}
using Test04 = Use<std::tuple<std::tuple<NonStructuralType>, StructuralType>{
    std::tuple<NonStructuralType>{NonStructuralType{}}, StructuralType{}}>;

#else

// expected-no-diagnostics

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
