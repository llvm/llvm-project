//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_FLAGS: -D_LIBCPP_ENABLE_CXX20_REMOVED_RAW_STORAGE_ITERATOR
// ADDITIONAL_COMPILE_FLAGS: -D_LIBCPP_DISABLE_DEPRECATION_WARNINGS

// raw_storage_iterator associated types

#include <cstddef>
#include <iterator>
#include <memory>
#include <type_traits>

#include "test_macros.h"

struct T;
typedef T* OutputIt;
typedef std::raw_storage_iterator<OutputIt, T> It;

static_assert(std::is_same<It::iterator_category, std::output_iterator_tag>::value, "");
static_assert(std::is_same<It::value_type, void>::value, "");
#if TEST_STD_VER > 17 && defined(_LIBCPP_VERSION)
// In C++20 and later, libc++ gives raw_storage_iterator a non-void
// difference_type as a conforming extension (the iterator is removed from the
// standard in C++20). Other implementations are not required to do this, so
// only check for the libc++ extension when building against libc++.
static_assert(std::is_same<It::difference_type, std::ptrdiff_t>::value, "");
#elif TEST_STD_VER > 17
static_assert(std::is_same<It::difference_type, void>::value, "");
#else
static_assert(std::is_same<It::difference_type, void>::value, "");
#endif
static_assert(std::is_same<It::pointer, void>::value, "");
static_assert(std::is_same<It::reference, void>::value, "");
