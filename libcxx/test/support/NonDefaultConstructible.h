//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef NONDEFAULTCONSTRUCTIBLE_H
#define NONDEFAULTCONSTRUCTIBLE_H

#include "test_macros.h"

// A copyable and movable type that is not default constructible.
class NonDefaultConstructible {
  int data_;

public:
  NonDefaultConstructible() = delete;
  TEST_CONSTEXPR explicit NonDefaultConstructible(int data) : data_(data) {}

  TEST_CONSTEXPR int get() const { return data_; }

  friend TEST_CONSTEXPR bool operator==(const NonDefaultConstructible& x, const NonDefaultConstructible& y) {
    return x.data_ == y.data_;
  }
  friend TEST_CONSTEXPR bool operator!=(const NonDefaultConstructible& x, const NonDefaultConstructible& y) {
    return x.data_ != y.data_;
  }
  friend TEST_CONSTEXPR bool operator<(const NonDefaultConstructible& x, const NonDefaultConstructible& y) {
    return x.data_ < y.data_;
  }
  friend TEST_CONSTEXPR bool operator<=(const NonDefaultConstructible& x, const NonDefaultConstructible& y) {
    return x.data_ <= y.data_;
  }
  friend TEST_CONSTEXPR bool operator>(const NonDefaultConstructible& x, const NonDefaultConstructible& y) {
    return x.data_ > y.data_;
  }
  friend TEST_CONSTEXPR bool operator>=(const NonDefaultConstructible& x, const NonDefaultConstructible& y) {
    return x.data_ >= y.data_;
  }
};

#endif // NONDEFAULTCONSTRUCTIBLE_H
