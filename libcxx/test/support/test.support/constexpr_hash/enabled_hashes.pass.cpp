//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// "support/constexpr_hash.h"

// Test that "support/constexpr_hash.h" provides all of the arithmetic, enum, and pointer
// hash specializations, and that they work during constant evaluation.

#include "constexpr_hash.h"
#include "poisoned_hash_helper.h"
#include "test_macros.h"

struct TestConstexprHashEnabled {
  template <class Key>
  constexpr void operator()() const {
    test_hash_enabled<Key, support::constexpr_hash<Key>>();
  }
};

// We use the same types that std::hash uses, except for pointers since pointers can't be hashed during constant evaluation
using SupportedConstexprHashTypes =
    types::concatenate_t<types::arithmetic_types, types::type_list<Enum, EnumClass, std::nullptr_t>>;

// Test that each of the library hash specializations for arithmetic types,
// enum types, and pointer types are available and enabled.
template <class Types = SupportedConstexprHashTypes>
constexpr bool test_constexpr_hash_specializations_available() {
  types::for_each(Types(), TestConstexprHashEnabled());
  return true;
}

int main(int, char**) {
  test_library_hash_specializations_available();
  static_assert(test_constexpr_hash_specializations_available());

  return 0;
}
