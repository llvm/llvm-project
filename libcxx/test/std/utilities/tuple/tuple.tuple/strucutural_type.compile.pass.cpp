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

// Check that `std::tuple<T...>` is a structural type.

static_assert(std::same_as<Use<std::tuple<>{}>, Use<std::tuple<>{}>>);

// Check that `std::tuple<T...>` is a structural type when T... are structural types.

template <typename T>
struct StructuralType {
  T i;
};

static_assert(std::same_as<Use<std::tuple<StructuralType<int>>{StructuralType<int>{}}>,
                           Use<std::tuple<StructuralType<int>>{StructuralType<int>{}}>>);
static_assert(std::same_as<
              Use<std::tuple<StructuralType<int>, StructuralType<int>>{StructuralType<int>{}, StructuralType<int>{}}>,
              Use<std::tuple<StructuralType<int>, StructuralType<int>>{StructuralType<int>{}, StructuralType<int>{}}>>);

// Check that `std::tuple<T...>` is a structural type when T... are nested tuples.
static_assert(std::same_as<Use<std::tuple<std::tuple<StructuralType<int>>, StructuralType<int>>{
                               std::tuple<StructuralType<int>>{StructuralType<int>{}}, StructuralType<int>{}}>,
                           Use<std::tuple<std::tuple<StructuralType<int>>, StructuralType<int>>{
                               std::tuple<StructuralType<int>>{StructuralType<int>{}}, StructuralType<int>{}}>>);

// Check that `std::tuple<T...>` is a structural type when T... with various values.
static_assert(std::same_as<Use<std::tuple<StructuralType<int>>{StructuralType<int>{1}}>,
                           Use<std::tuple<StructuralType<int>>{StructuralType<int>{1}}>>);
static_assert(!std::same_as<Use<std::tuple<StructuralType<int>>{StructuralType<int>{1}}>,
                            Use<std::tuple<const StructuralType<int>>{StructuralType<int>{1}}>>);
static_assert(!std::same_as<Use<std::tuple<StructuralType<int>>{StructuralType<int>{1}}>,
                            Use<std::tuple<StructuralType<int>>{StructuralType<int>{2}}>>);
static_assert(
    std::same_as<
        Use<std::tuple<StructuralType<int>, StructuralType<int>>{StructuralType<int>{1}, StructuralType<int>{2}}>,
        Use<std::tuple<StructuralType<int>, StructuralType<int>>{StructuralType<int>{1}, StructuralType<int>{2}}>>);
static_assert(
    !std::same_as<
        Use<std::tuple<StructuralType<int>, StructuralType<int>>{StructuralType<int>{1}, StructuralType<int>{2}}>,
        Use<std::tuple<StructuralType<int>, StructuralType<int>>{StructuralType<int>{2}, StructuralType<int>{2}}>>);

// Check that `std::tuple<T...>` is a structural type when T... are structural types with various structural types.
static_assert(std::same_as<Use<std::tuple<StructuralType<int>, StructuralType<char>>{StructuralType<int>{1}, 'a'}>,
                           Use<std::tuple<StructuralType<int>, StructuralType<char>>{StructuralType<int>{1}, 'a'}>>);
static_assert(!std::same_as<Use<std::tuple<StructuralType<int>, StructuralType<char>>{StructuralType<int>{1}, 'a'}>,
                            Use<std::tuple<StructuralType<int>, StructuralType<char>>{StructuralType<int>{2}, 'a'}>>);
static_assert(!std::same_as<Use<std::tuple<StructuralType<int>, StructuralType<char>>{StructuralType<int>{1}, 'a'}>,
                            Use<std::tuple<StructuralType<int>, StructuralType<char>>{StructuralType<int>{1}, 'z'}>>);

// Check that `std::tuple<T...>` is a structural type when T... is an empty type.

struct EmptyType {};

static_assert(std::same_as<Use<std::tuple<EmptyType>{EmptyType{}}>, Use<std::tuple<EmptyType>{EmptyType{}}>>);

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
