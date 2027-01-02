//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <vector>
// vector<bool>

// static void swap(reference x, reference y) noexcept;

// ADDITIONAL_COMPILE_FLAGS: -D_LIBCPP_DISABLE_DEPRECATION_WARNINGS

#include <vector>
#include <cassert>

#include "test_macros.h"

TEST_CONSTEXPR_CXX20 bool tests() {
  bool a[] = {false, true, false, true};
  bool* an = a + sizeof(a) / sizeof(a[0]);

  std::vector<bool> v(a, an);
  std::vector<bool>::reference r1 = v[0];
  std::vector<bool>::reference r2 = v[3];

  ASSERT_SAME_TYPE(void, decltype(v.swap(r1, r2)));
  ASSERT_NOEXCEPT(v.swap(r1, r2));

  assert(!r1);
  assert(r2);
  v.swap(r1, r2);
  assert(r1);
  assert(!r2);

  return true;
}

int main(int, char**) {
  tests();
#if TEST_STD_VER > 17
  static_assert(tests());
#endif
  return 0;
}
