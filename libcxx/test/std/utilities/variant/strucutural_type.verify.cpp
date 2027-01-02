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

struct StructuralType {
  int i;
};

class NonStructuralType {
  [[maybe_unused]] int i;
};

// expected-error@+1 {{std::variant<NonStructuralType>' of non-type template parameter is not a structural type}}
using Test01 = Use<std::variant<NonStructuralType>{}>;
// expected-error@+1 {{std::variant<NonStructuralType>' of non-type template parameter is not a structural type}}
using Test02 = Use<std::variant<NonStructuralType>{NonStructuralType{}}>;
// expected-error@+1 {{std::variant<StructuralType, NonStructuralType>' of non-type template parameter is not a structural type}}
using Test03 = Use<std::variant<StructuralType, NonStructuralType>{StructuralType{}}>;
// expected-error@+1 {{type 'std::variant<std::variant<NonStructuralType>, StructuralType>' of non-type template parameter is not a structural type}}
using Test04 = Use<std::variant<std::variant<NonStructuralType>, StructuralType>{
    std::variant<NonStructuralType>{NonStructuralType{}}}>;

#else

// expected-no-diagnostics

#endif // TEST_HAS_STRUCTURAL_TYPE_ATTRIBUTE
