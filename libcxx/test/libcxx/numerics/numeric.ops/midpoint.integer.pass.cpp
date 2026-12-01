//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// UNSUPPORTED: c++03, c++11, c++14, c++17
// <numeric>

// template <class _Tp>
// _Tp midpoint(_Tp __a, _Tp __b) noexcept
//

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <numeric>

#include "test_macros.h"
#include "type_algorithms.h"

//  Users are not supposed to provide template argument lists for
//  functions in the standard library (there's an exception for min and max)
//  However, libc++ protects against this for pointers. The use of T(0)
//  in the test cases resolves potential ambiguity in template argument deduction
//  for the std::midpoint function.

template <typename T>
void test()
{
  ASSERT_SAME_TYPE(T, decltype(std::midpoint<T>(T(0), T(0))));
}

int main(int, char**)
{
  constexpr auto test_type = []<class T> { ASSERT_SAME_TYPE(T, decltype(std::midpoint<T>(T(0), T(0)))); };

  types::for_each(types::integral_types, test_type);
  types::for_each(types::bit_ints_of_widths<8, 16, 32, 64, 128>, test_type);

  return 0;
}
