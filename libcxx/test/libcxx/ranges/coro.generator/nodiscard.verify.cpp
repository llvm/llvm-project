//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// Check that generator, iterator and promise_type functions are marked [[nodiscard]].

#include <generator>
#include <memory>
#include <ranges>
#include <utility>

using Generator = std::generator<int>;

void test(Generator& gen, std::ranges::iterator_t<Generator> it) {
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  gen.begin();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  gen.end();

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  *it;
}

void test_promise(Generator::promise_type& promise, Generator& lvalue, Generator&& rvalue) {
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  promise.get_return_object();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  promise.initial_suspend();
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  promise.final_suspend();

  const int value = 42;
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  promise.yield_value(42);
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  promise.yield_value(value);
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  promise.yield_value(std::ranges::elements_of(std::move(rvalue)));
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  promise.yield_value(std::ranges::elements_of(lvalue));
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  promise.yield_value(std::ranges::elements_of(std::views::iota(0, 3)));
}

struct Owner {};

void test_allocation(Owner& owner, std::allocator<int> alloc) {
  using Promise      = Generator::promise_type;
  using AllocPromise = std::generator<int, void, std::allocator<int>>::promise_type;

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  Promise::operator new(1);
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  Promise::operator new(1, std::allocator_arg, alloc);
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  Promise::operator new(1, owner, std::allocator_arg, alloc);

  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  AllocPromise::operator new(1);
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  AllocPromise::operator new(1, std::allocator_arg, alloc);
  // expected-warning@+1 {{ignoring return value of function declared with 'nodiscard' attribute}}
  AllocPromise::operator new(1, owner, std::allocator_arg, alloc);
}
