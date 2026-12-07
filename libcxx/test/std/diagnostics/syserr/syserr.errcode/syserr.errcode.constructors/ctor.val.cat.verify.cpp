//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// XFAIL: FROZEN-CXX03-HEADERS-FIXME

// <system_error>

// class error_condition

//   error_condition(int val, const error_category&& cat) = delete;

#include <string>
#include <system_error>

#include "test_macros.h"

class custom_category : public std::error_category {
public:
  const char* name() const TEST_NOEXCEPT /*final*/ { return nullptr; }
  std::string message(int) const /*final*/ { return std::string(); }
};

void test() {
  // expected-error@+1 {{call to deleted constructor of 'std::error_condition'}}
  std::error_condition ec(50, custom_category());
}
