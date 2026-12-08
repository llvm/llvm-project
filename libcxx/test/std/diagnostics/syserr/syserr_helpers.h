//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TEST_SYSERR_HELPERS_H
#define TEST_SYSERR_HELPERS_H

#include <system_error>
#include <string>
#include <type_traits>
#include <utility>

#include "test_macros.h"

class custom_category : public std::error_category {
public:
  const char* name() const TEST_NOEXCEPT /*final*/ { return nullptr; }
  std::string message(int) const /*final*/ { return std::string(); }
};

template <class EC, int Val, class ECat, class = void>
struct has_member_assign : std::false_type {};

template <class EC, int Val, class ECat>
struct has_member_assign<
    EC,
    Val,
    ECat,
    typename std::enable_if<
        std::is_same<decltype(std::declval<EC&>().assign(Val, std::declval<ECat>())), void>::value>::type>
    : std::true_type {};

#endif // TEST_SYSERR_HELPERS_H
