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

// Check that `std::optional<T>` is not a structural type when T is not a structural type.

class NonStructuralType {
  [[maybe_unused]] int i;
} nsto;

// expected-error@+1 {{type 'std::optional<NonStructuralType>' of non-type template parameter is not a structural type}}
using Test01 = Use<std::optional<NonStructuralType>{}>;
// expected-error@+1 {{type 'std::optional<NonStructuralType>' of non-type template parameter is not a structural type}}
using Test02 = Use<std::optional<NonStructuralType>{NonStructuralType{}}>;

#else

// expected-no-diagnostics

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
