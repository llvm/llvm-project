//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <generator>
// LWG 3900: An incompatible allocator argument must not cause fallback to default allocation.

#include <generator>

#include <concepts>
#include <memory>
#include <memory_resource>

// expected-error@*:* {{the allocator argument must be convertible to the generator's allocator type}}
// expected-error@*:* {{no matching conversion for static_cast}}
std::pmr::generator<int> generate(std::allocator_arg_t, std::pmr::memory_resource&) { co_yield 42; }

// An explicit conversion does not satisfy the Mandates for either allocator-extended overload.
struct AllocatorArgument {
  explicit operator std::allocator<int>() const { return {}; }
};
static_assert(!std::convertible_to<const AllocatorArgument&, std::allocator<int>>);

// expected-error@*:* {{the allocator argument must be convertible to the generator's allocator type}}
std::generator<int, void, std::allocator<int>> generate(std::allocator_arg_t, AllocatorArgument) { co_yield 42; }

struct Owner {
  // expected-error@*:* {{the allocator argument must be convertible to the generator's allocator type}}
  std::generator<int, void, std::allocator<int>> generate(std::allocator_arg_t, AllocatorArgument) { co_yield 42; }
};
