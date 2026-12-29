//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TEST_HASH_H
#define TEST_HASH_H

#include <cstddef>
#include <utility>

#include "test_macros.h"

template <class T, template <class Key> class Hash = std::hash>
class test_hash {
  int data_;

public:
  TEST_CONSTEXPR_CXX26 explicit test_hash(int data = 0) : data_(data) {}

  TEST_CONSTEXPR_CXX26 std::size_t operator()(const T& x) const { return Hash<T>()(x); }

  TEST_CONSTEXPR_CXX26 bool operator==(const test_hash& c) const { return data_ == c.data_; }
};

#endif // TEST_HASH_H
