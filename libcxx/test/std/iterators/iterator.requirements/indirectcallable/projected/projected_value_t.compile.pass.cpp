//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// <iterator>

// template<indirectly_readable I, indirectly_regular_unary_invocable<I> Proj>
//   using projected_value_t = remove_cvref_t<invoke_result_t<Proj&, iter_value_t<I>&>>;

#include <iterator>

#include <concepts>
#include <functional>
#include <vector>

#include "test_iterators.h"

struct S {};

// The identity projection yields the value type of the iterator, without cv-qualifiers.
static_assert(std::same_as<std::projected_value_t<int*, std::identity>, int>);
static_assert(std::same_as<std::projected_value_t<const int*, std::identity>, int>);
static_assert(std::same_as<std::projected_value_t<S*, std::identity>, S>);

// Projections returning references: cv-qualifiers and references are removed.
static_assert(std::same_as<std::projected_value_t<S*, int S::*>, int>);
static_assert(std::same_as<std::projected_value_t<S*, const long& (S::*)() const>, long>);
static_assert(std::same_as<std::projected_value_t<S*, S && (S::*)()>, S>);

// Projections returning prvalues.
static_assert(std::same_as<std::projected_value_t<S*, S* (S::*)() const>, S*>);
static_assert(std::same_as<std::projected_value_t<int*, double (*)(int)>, double>);

// The result doesn't depend on the iterator category.
static_assert(std::same_as<std::projected_value_t<cpp17_input_iterator<S*>, int S::*>, int>);
static_assert(std::same_as<std::projected_value_t<cpp20_input_iterator<S*>, int S::*>, int>);
static_assert(std::same_as<std::projected_value_t<forward_iterator<S*>, int S::*>, int>);
static_assert(std::same_as<std::projected_value_t<bidirectional_iterator<S*>, int S::*>, int>);
static_assert(std::same_as<std::projected_value_t<random_access_iterator<S*>, int S::*>, int>);
static_assert(std::same_as<std::projected_value_t<contiguous_iterator<S*>, int S::*>, int>);

// The projection is invoked with an lvalue of the value type (iter_value_t<I>&). The value type is a cv-unqualified
// object type, so iter_value_t<I>& is potentially different from the reference type of the iterator.
// For const int*, iter_value_t<I>& is int& while iter_reference_t<I> is const int&.
struct ValueOrReference {
  int operator()(std::iter_value_t<const int*>&) const;
  long operator()(std::iter_reference_t<const int*>) const;
};
static_assert(std::same_as<std::projected_value_t<const int*, ValueOrReference>, int>);

// In particular, the result is the value type for iterators whose reference type is a proxy.
static_assert(std::same_as<std::projected_value_t<std::vector<bool>::iterator, std::identity>, bool>);

// The projection is invoked as a non-const, non-volatile lvalue (Proj&).
struct QualifiedCallOperators {
  int operator()(int&) &;
  long operator()(int&) const&;
  long operator()(int&) volatile&;
  long operator()(int&) const volatile&;
  long operator()(int&) &&;
  long operator()(int&) const&&;
  long operator()(int&) volatile&&;
  long operator()(int&) const volatile&&;
};
static_assert(std::same_as<std::projected_value_t<int*, QualifiedCallOperators>, int>);

template <class I, class Proj>
constexpr bool has_projected_value = requires { typename std::projected_value_t<I, Proj>; };

static_assert(has_projected_value<int*, std::identity>);
static_assert(!has_projected_value<int, std::identity>); // int isn't indirectly_readable
static_assert(!has_projected_value<int*, int>);          // int isn't invocable
