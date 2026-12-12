//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <ranges>

//   template <view V>
//     requires input_range<V>
//   class chunk_view;
//
//   template <view V>
//     requires forward_range<V>
//   class chunk_view<_View>;

#include <ranges>
#include <utility>

#include "test_iterators.h"
#include "test_range.h"

template <class View>
concept __can_form_chunk_view = requires { typename std::ranges::chunk_view<View>; };

// Test whether chunk_view can be formed when the template argument is an input_range but not a view
static_assert(std::ranges::input_range<test_non_const_range<cpp17_input_iterator>>);
static_assert(!std::ranges::view<test_non_const_range<cpp17_input_iterator>>);
static_assert(!__can_form_chunk_view<test_non_const_range<cpp17_input_iterator>>);

// Test whether chunk_view can be formed when the template argument is not an input_range but a view
static_assert(!std::ranges::input_range<test_view<cpp17_output_iterator>>);
static_assert(std::ranges::view<test_view<cpp17_output_iterator>>);
static_assert(!__can_form_chunk_view<test_view<cpp17_output_iterator>>);

// Test whether chunk_view can be formed when the template argument is both an input_range and a view
static_assert(std::ranges::input_range<std::ranges::subrange<cpp17_input_iterator<int*>, sentinel_wrapper<cpp17_input_iterator<int*>>>>);
static_assert(std::ranges::view<std::ranges::subrange<cpp17_input_iterator<int*>, sentinel_wrapper<cpp17_input_iterator<int*>>>>);
static_assert(__can_form_chunk_view<
                  std::ranges::subrange<cpp17_input_iterator<int*>, sentinel_wrapper<cpp17_input_iterator<int*>>>>);

// Test whether chunk_view can be formed when the template argument is both a forward_range and a view
static_assert(std::ranges::forward_range<test_view<forward_iterator>>);
static_assert(std::ranges::view<test_view<forward_iterator>>);
static_assert(__can_form_chunk_view<test_view<forward_iterator>>);

// Test whether chunk_view itself models view
static_assert(std::ranges::view<std::ranges::chunk_view<
                  std::ranges::subrange<cpp17_input_iterator<int*>, sentinel_wrapper<cpp17_input_iterator<int*>>>>>);
