//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <system_error>

// class error_code

//   error_code(int val, const error_category& cat);
//   error_condition(int val, const error_category&& cat) = delete;

#include <system_error>
#include <cassert>

#include "../../syserr_helpers.h"
#include "test_macros.h"

static_assert(std::is_constructible<std::error_code, int, const std::error_category&>::value, "");
static_assert(std::is_constructible<std::error_code, int, const custom_category&>::value, "");
LIBCPP_NON_FROZEN_STATIC_ASSERT(!std::is_constructible<std::error_code, int, std::error_category>::value, "");
LIBCPP_NON_FROZEN_STATIC_ASSERT(!std::is_constructible<std::error_code, int, custom_category>::value, "");

int main(int, char**)
{
    {
        std::error_code ec(6, std::system_category());
        assert(ec.value() == 6);
        assert(ec.category() == std::system_category());
    }
    {
        std::error_code ec(8, std::generic_category());
        assert(ec.value() == 8);
        assert(ec.category() == std::generic_category());
    }

  return 0;
}
