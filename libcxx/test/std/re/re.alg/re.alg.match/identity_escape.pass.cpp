//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// XFAIL: FROZEN-CXX03-HEADERS-FIXME

// LWG 2584: <regex> ECMAScript IdentityEscape is ambiguous

#include <cassert>
#include <regex>

int main(int, char**) {
  assert(std::regex_match("z", std::regex("\\z")));
  assert(std::regex_match("a", std::regex("[\\a]")));

  return 0;
}
