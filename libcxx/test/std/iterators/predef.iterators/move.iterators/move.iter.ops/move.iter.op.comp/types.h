//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TEST_STD_ITERATORS_PREDEF_ITERATORS_MOVE_ITERATORS_MOVE_ITER_OPS_MOVE_ITER_OP_COMP_TYPES_H
#define TEST_STD_ITERATORS_PREDEF_ITERATORS_MOVE_ITERATORS_MOVE_ITER_OPS_MOVE_ITER_OP_COMP_TYPES_H

#include <iterator>

#include "test_macros.h"

// Only operator< is needed to implement the ordering operators of move_iterator.
struct CustomIt {
  using value_type        = int;
  using difference_type   = int;
  using reference         = int&;
  using pointer           = int*;
  using iterator_category = std::input_iterator_tag;
  CustomIt()              = default;
  TEST_CONSTEXPR_CXX17 explicit CustomIt(int* p) : p_(p) {}
  int& operator*() const;
  CustomIt& operator++();
  CustomIt operator++(int);
  TEST_CONSTEXPR_CXX17 friend bool operator<(const CustomIt& a, const CustomIt& b) { return a.p_ < b.p_; }
#if TEST_STD_VER == 3 && defined(_LIBCPP_USE_FROZEN_CXX03_HEADERS)
  // The frozen C++03 implementation calls the corresponding underlying operator.
  friend bool operator>(const CustomIt& a, const CustomIt& b) { return a.p_ > b.p_; }
  friend bool operator<=(const CustomIt& a, const CustomIt& b) { return a.p_ <= b.p_; }
  friend bool operator>=(const CustomIt& a, const CustomIt& b) { return a.p_ >= b.p_; }
#endif
  int* p_ = nullptr;
};

#if TEST_STD_VER >= 11
// Only the comparison from CustomIt to int* is available.
TEST_CONSTEXPR_CXX17 inline bool operator<(const CustomIt& a, int* b) { return a.p_ < b; }
#endif

#if TEST_STD_VER >= 20
using CustomMoveIt  = std::move_iterator<CustomIt>;
using PointerMoveIt = std::move_iterator<int*>;

struct BadResult : CustomIt {
  friend void operator<(const BadResult&, const BadResult&);
};

// Only an implicit conversion to bool is required.
struct ImplicitConversionOnly {
  constexpr operator int() const { return 1; }
  explicit operator bool() const = delete;
};
struct ImplicitResult : CustomIt {
  friend constexpr ImplicitConversionOnly operator<(const ImplicitResult&, const ImplicitResult&) { return {}; }
};
#endif

#endif // TEST_STD_ITERATORS_PREDEF_ITERATORS_MOVE_ITERATORS_MOVE_ITER_OPS_MOVE_ITER_OP_COMP_TYPES_H
