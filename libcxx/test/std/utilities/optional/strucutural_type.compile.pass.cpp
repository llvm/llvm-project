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

// Check that `std::optional<T>` is a structural type when T is a structural type.

struct StructuralType {
  int i;

  friend constexpr bool operator==(const StructuralType& lhs, const StructuralType& rhs) { return lhs.i == rhs.i; }
};
static_assert(StructuralType{1} == StructuralType{1});
static_assert(StructuralType{1} != StructuralType{2});

static_assert(std::same_as<Use<std::optional<StructuralType>{}>, Use<std::optional<StructuralType>{}>>);
static_assert(!std::same_as<Use<std::optional<StructuralType>{}>, Use<std::optional<const StructuralType>{}>>);
static_assert(
    !std::same_as<Use<std::optional<StructuralType>{}>, Use<std::optional<StructuralType>{StructuralType{1}}>>);
static_assert(std::same_as<Use<std::optional<StructuralType>{StructuralType{1}}>,
                           Use<std::optional<StructuralType>{StructuralType{1}}>>);
static_assert(!std::same_as<Use<std::optional<StructuralType>{StructuralType{1}}>,
                            Use<std::optional<StructuralType>{StructuralType{2}}>>);
static_assert(!std::same_as<Use<std::optional<StructuralType>{StructuralType{1}}>,
                            Use<std::optional<const StructuralType>{StructuralType{1}}>>);

// Check that `std::optional<T&>` is a structural type when T& is referencing a structural type.

StructuralType sto1_1{1};
StructuralType sto1_2{1};
StructuralType sto2_1{2};

static_assert(std::same_as<Use<std::optional<StructuralType&>{}>, Use<std::optional<StructuralType&>{}>>);
static_assert(!std::same_as<Use<std::optional<StructuralType&>{}>, Use<std::optional<const StructuralType&>{}>>);
static_assert(!std::same_as<Use<std::optional<StructuralType&>{}>, Use<std::optional<const StructuralType&>{sto1_1}>>);
static_assert(std::same_as<Use<std::optional<StructuralType&>{sto1_1}>, Use<std::optional<StructuralType&>{sto1_1}>>);
static_assert(
    !std::same_as<Use<std::optional<StructuralType&>{sto1_1}>, Use<std::optional<const StructuralType&>{sto1_1}>>);
static_assert(!std::same_as<Use<std::optional<StructuralType&>{sto1_1}>, Use<std::optional<StructuralType&>{sto1_2}>>);
static_assert(!std::same_as<Use<std::optional<StructuralType&>{sto1_1}>, Use<std::optional<StructuralType&>{sto2_1}>>);

// Check that `std::optional<T&>` is a structural type when T& is referencing a non-structural type object.

class NonStructuralType {
public:
  constexpr NonStructuralType(int i) : i(i) {}

private:
  [[maybe_unused]] int i;

  friend constexpr bool operator==(const NonStructuralType& lhs, const NonStructuralType& rhs) {
    return lhs.i == rhs.i;
  }
};
static_assert(NonStructuralType{1} == NonStructuralType{1});
static_assert(NonStructuralType{1} != NonStructuralType{2});

NonStructuralType nsto1_1{1};
NonStructuralType nsto1_2{1};
NonStructuralType nsto2_1{2};

static_assert(std::same_as<Use<std::optional<NonStructuralType&>{}>, Use<std::optional<NonStructuralType&>{}>>);
static_assert(!std::same_as<Use<std::optional<NonStructuralType&>{}>, Use<std::optional<const NonStructuralType&>{}>>);
static_assert(
    !std::same_as<Use<std::optional<NonStructuralType&>{}>, Use<std::optional<const NonStructuralType&>{nsto1_1}>>);
static_assert(
    std::same_as<Use<std::optional<NonStructuralType&>{nsto1_1}>, Use<std::optional<NonStructuralType&>{nsto1_1}>>);
static_assert(!std::same_as<Use<std::optional<NonStructuralType&>{nsto1_1}>,
                            Use<std::optional<const NonStructuralType&>{nsto1_1}>>);
static_assert(
    !std::same_as<Use<std::optional<NonStructuralType&>{nsto1_1}>, Use<std::optional<NonStructuralType&>{nsto1_2}>>);
static_assert(
    !std::same_as<Use<std::optional<NonStructuralType&>{nsto1_1}>, Use<std::optional<NonStructuralType&>{nsto2_1}>>);

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
