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

// Check that `std::tuple<T>` is not a structural type when T is not a structural type.

struct StructuralType {
  int i;
};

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
