//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <ranges>

// Test that functions are marked [[nodiscard]].

#include <ranges>
#include <utility>

#include "test_iterators.h"
#include "test_range.h"

void test() {
  int input_range[] = {1, 2, 3, 4, 5, 6};
  auto input_view =
      std::ranges::subrange<cpp17_input_iterator<int*>, sized_sentinel<cpp17_input_iterator<int*>>>(
          cpp17_input_iterator<int*>(input_range),
          sized_sentinel<cpp17_input_iterator<int*>>(cpp17_input_iterator<int*>(input_range + 6))) |
      std::views::chunk(2);

  // [range.chunk.view.input]

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::as_const(input_view).base();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::move(input_view).base();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  input_view.begin();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  input_view.end();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  input_view.size();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::as_const(input_view).size();

  // [range.chunk.outer.iter]

  auto outer = input_view.begin();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  *outer;

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::default_sentinel - outer;
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  outer - std::default_sentinel;

  // [range.chunk.outer.value]

  auto value = *outer;

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  value.begin();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  value.end();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  value.size();

  // [range.chunk.inner.iter]

  auto inner = value.begin();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  inner.base();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  *inner;

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::default_sentinel - inner;
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  inner - std::default_sentinel;

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  iter_move(std::as_const(inner));

  // [range.chunk.view.fwd]

  int range[6] = {1, 2, 3, 4, 5, 6};
  auto view    = std::views::chunk(range, 2);

  // `test_view` is not a `simple_view`.
  auto non_simple_view = std::views::chunk(test_view<random_access_iterator>{}, 2);

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::as_const(view).base();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::move(view).base();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  non_simple_view.begin();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::as_const(view).begin();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  non_simple_view.end();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::as_const(view).end();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  view.size();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::as_const(view).size();

  // [range.chunk.fwd.iter]

  auto it = view.begin();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  it.base();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  *it;

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  it[0];

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  it + 1;
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  1 + it;
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  it - 1;
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  view.end() - it;
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::default_sentinel - it;
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  it - std::default_sentinel;

  // [range.chunk.overview]

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::views::chunk(range, 3);
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  std::views::chunk(3);
}
