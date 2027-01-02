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

// Check that `std::span` is a structural type when the element type is a structural type.

struct StructuralType {
  int i;
};
StructuralType sto_arr1[94];

static_assert(std::same_as<Use<std::span<StructuralType>{sto_arr1}>, Use<std::span<StructuralType>{sto_arr1}>>);
static_assert(std::same_as<Use<std::span<StructuralType, 94>{sto_arr1}>, Use<std::span<StructuralType, 94>{sto_arr1}>>);

// Check that `std::span` is not a structural type when the element type is not a structural type.

class NonStructuralType {
  [[maybe_unused]] int i;
};
NonStructuralType nsto_arr1[94];

static_assert(std::same_as<Use<std::span<NonStructuralType>{nsto_arr1}>, Use<std::span<NonStructuralType>{nsto_arr1}>>);
static_assert(
    std::same_as<Use<std::span<NonStructuralType, 94>{nsto_arr1}>, Use<std::span<NonStructuralType, 94>{nsto_arr1}>>);

// Check that `std::span` is not a structural type when the element type is a structural type but the size is different.

StructuralType sto_arr2[82];

static_assert(!std::same_as<Use<std::span<StructuralType>{sto_arr1}>, Use<std::span<StructuralType>{sto_arr2}>>);

// Check that `std::span` is not a structural type when the element type is not a structural type and the size is different.

NonStructuralType nsto_arr2[82];

static_assert(
    !std::same_as<Use<std::span<NonStructuralType>{nsto_arr1}>, Use<std::span<NonStructuralType>{nsto_arr2}>>);

// Check that `std::span` is not a structural type when the element type is a structural type but referencing different arrays.

static StructuralType sto_arr3[94];

static_assert(!std::same_as<Use<std::span<StructuralType>{sto_arr1}>, Use<std::span<StructuralType>{sto_arr3}>>);
static_assert(
    !std::same_as<Use<std::span<StructuralType, 94>{sto_arr1}>, Use<std::span<StructuralType, 94>{sto_arr3}>>);

// Check that `std::span` is not a structural type when the element type is not a structural type but referencing different arrays.

static NonStructuralType nsto_arr3[94];

static_assert(
    !std::same_as<Use<std::span<NonStructuralType>{nsto_arr1}>, Use<std::span<NonStructuralType>{nsto_arr3}>>);
static_assert(
    !std::same_as<Use<std::span<NonStructuralType, 94>{nsto_arr1}>, Use<std::span<NonStructuralType, 94>{nsto_arr3}>>);

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
