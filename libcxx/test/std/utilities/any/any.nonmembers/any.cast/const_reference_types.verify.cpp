//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++17

// <any>

// template <class ValueType>
// ValueType const* any_cast(any const *) noexcept;

// const ValueType* is ill-formed for a reference ValueType, so this overload
// doesn't participate and any_cast(any&&) is called on a temporary any that
// holds the pointer. That overload mandates is_constructible_v<ValueType, U>,
// which is false for a non-const lvalue reference.

#include <any>

void test() {
  std::any a1       = 1;
  const std::any& a = a1;

  // expected-error-re@any:* {{static assertion failed{{.*}}ValueType is required to be an rvalue reference or a CopyConstructible type}}
  // expected-error@any:* {{non-const lvalue reference to type 'int' cannot bind to a temporary}}
  (void)std::any_cast<int&>(&a);
}
