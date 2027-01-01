//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Exercise _LIBCPP_ABI_TRIVIALLY_COPYABLE_PAIR across all CI configurations
// (including ABI v1, GCC, and each C++20+ standard), since only the single
// generic-abi-unstable job enables it via LIBCXX_ABI_UNSTABLE.

// UNSUPPORTED: c++03
// UNSUPPORTED: libcpp-deprecated-abi-disable-pair-trivial-copy-ctor

// The test suite needs to define ABI macros on the command line when modules
// are enabled.
// ADDITIONAL_COMPILE_FLAGS: -fno-modules
// ADDITIONAL_COMPILE_FLAGS: -D_LIBCPP_ABI_TRIVIALLY_COPYABLE_PAIR
// ADDITIONAL_COMPILE_FLAGS: -Wno-macro-redefined

#include "abi.trivially_copyable.compile.pass.cpp"
