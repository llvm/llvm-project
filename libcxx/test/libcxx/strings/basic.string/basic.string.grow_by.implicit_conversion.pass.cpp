//===----------------------------------------------------------------------===//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14, c++17

// RUN: %{cxx} %s %{flags} %{compile_flags} -fsanitize=implicit-conversion -O1 %{link_flags} -o %t.exe
// RUN: %t.exe

#include <string>

int main(int, char**) {
  std::u8string  s8  = u8"012345678901234567890123456789";
  std::u16string s16 = u"012345678901234567890123456789";
  std::u32string s32 = U"012345678901234567890123456789";
  return 0;
}
