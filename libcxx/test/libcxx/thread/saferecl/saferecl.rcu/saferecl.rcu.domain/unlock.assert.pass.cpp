//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <rcu>

// UNSUPPORTED: no-threads
// UNSUPPORTED: no-thread-local
// XFAIL: libcpp-has-no-experimental-rcu
// XFAIL: availability-rcu-missing
// REQUIRES: can-test-hardening-assertions-extensive
// REQUIRES: std-at-least-c++26

// The assertion is in dylib and the dylib cannot be compiled with
// observe as the logging symbols only exist in experimental dylib.
// As a result, even the test is compiled with observe semantics,
// the assertions in the dylib still have quick-enforce semantics.
// UNSUPPORTED: libcpp-assertion-semantic={{ignore|observe}}

#include <rcu>
#include <thread>

#include "make_test_thread.h"
#include "check_assertion.h"

int main(int, char**) {
  {
    auto l = [] { std::rcu_default_domain().lock(); };
    TEST_LIBCPP_ASSERT_FAILURE(
        support::make_test_jthread(l),
        "rcu_domain::unlock must be called before exiting a thread if rcu_domain::lock is called");
  }

  return 0;
}
