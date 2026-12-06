//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// This test intentionally passes a dummy non-null (std::streambuf*)1 pointer to verify it is
// never dereferenced, which crashes under cfi-unrelated-cast in basic_ios::rdbuf().
// ADDITIONAL_COMPILE_FLAGS(cfi): -fno-sanitize=cfi-unrelated-cast

// <ios>

// template <class charT, class traits> class basic_ios

// basic_streambuf<charT,traits>* rdbuf() const;

#include <ios>
#include <streambuf>
#include <cassert>

#include "test_macros.h"

int main(int, char**)
{
    {
        const std::ios ios(0);
        assert(ios.rdbuf() == 0);
    }
    {
        std::streambuf* sb = (std::streambuf*)1;
        const std::ios ios(sb);
        assert(ios.rdbuf() == sb);
    }

  return 0;
}
