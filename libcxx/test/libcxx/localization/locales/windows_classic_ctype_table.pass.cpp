//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <locale>

// REQUIRES: windows

// std::ctype<char>::classic_table() must return the "C" locale's table no
// matter which locale the calling thread has. libc++ used to return
// __pctype_func() on Windows, which is the table of the calling thread's
// current locale. Every ctype<char> built with a null table caches that
// pointer, and the CRT frees the table when the locale is replaced, so
// iostream parsing could later read freed memory.
//
// This test gives the thread a CP1252 locale, where bytes such as 0xE9 are
// letters but are not in "C", and checks that classic_table() still matches
// the "C" table.

#include <cassert>
#include <clocale>
#include <cstdlib>
#include <ctype.h>
#include <locale.h>
#include <locale>
#include <sstream>

#include "test_macros.h"

int main(int, char**) {
  // The thread starts in the "C" locale, whose table is static CRT data that
  // is never freed, so it is safe to keep this pointer.
  const unsigned short* const c_table = __pctype_func();
  assert(!(c_table[0xE9] & _ALPHA));

  // Give this thread its own locale, as libc++'s __locale_guard does.
  int previous_mode = _configthreadlocale(_ENABLE_PER_THREAD_LOCALE);
  assert(previous_mode != -1);

  assert(std::setlocale(LC_ALL, ".1252") != nullptr);
  assert(__pctype_func()[0xE9] & _ALPHA);

  const std::ctype<char>::mask* classic = std::ctype<char>::classic_table();
  for (std::size_t i = 0; i < std::ctype<char>::table_size; ++i)
    assert(classic[i] == c_table[i]);

  // Replacing the thread's locale frees the CP1252 table. The classic table
  // must not be affected.
  std::setlocale(LC_ALL, "C");
  for (std::size_t i = 0; i < std::ctype<char>::table_size; ++i)
    assert(classic[i] == c_table[i]);

  std::istringstream ss("239.255");
  ss.imbue(std::locale::classic());
  int a   = 0;
  char ch = 0;
  int b   = 0;
  ss >> a >> ch >> b;
  assert(ss);
  assert(a == 239);
  assert(ch == '.');
  assert(b == 255);

  _configthreadlocale(previous_mode);
  return EXIT_SUCCESS;
}
