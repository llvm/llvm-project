//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integration tests for direct POSIX environ reassignment and interactions.
///
//===----------------------------------------------------------------------===//

#include "src/stdlib/getenv.h"
#include "src/stdlib/setenv.h"
#include "src/stdlib/unsetenv.h"
#include "src/unistd/environ.h"

#include "test/IntegrationTest/test.h"

TEST_MAIN([[maybe_unused]] int argc, [[maybe_unused]] char **argv,
          [[maybe_unused]] char **envp) {
  // Direct environ reassignment replaces the active environment for lookups
  // and subsequent mutations.
  {
    ASSERT_EQ(LIBC_NAMESPACE::setenv("OLD_MANAGED", "stale", 1), 0);
    char **saved_managed = LIBC_NAMESPACE::environ;
    ASSERT_NE(saved_managed, nullptr);

    char custom_a[] = "CUSTOM_A=alpha";
    char custom_b[] = "CUSTOM_B=beta";
    char *custom_env[] = {custom_a, custom_b, nullptr};

    LIBC_NAMESPACE::environ = custom_env;
    ASSERT_EQ(LIBC_NAMESPACE::getenv("OLD_MANAGED"), nullptr);
    ASSERT_STREQ(LIBC_NAMESPACE::getenv("CUSTOM_A"), "alpha");
    ASSERT_STREQ(LIBC_NAMESPACE::getenv("CUSTOM_B"), "beta");

    // Switching back to the previously managed environ keeps prior entries
    // accessible and mutable.
    LIBC_NAMESPACE::environ = saved_managed;
    ASSERT_STREQ(LIBC_NAMESPACE::getenv("OLD_MANAGED"), "stale");
    ASSERT_EQ(LIBC_NAMESPACE::getenv("CUSTOM_A"), nullptr);
    ASSERT_EQ(LIBC_NAMESPACE::setenv("AFTER_REATTACH", "ok", 1), 0);
    ASSERT_STREQ(LIBC_NAMESPACE::getenv("AFTER_REATTACH"), "ok");

    // Mutating after switching to an external array copies the external array
    // without reintroducing old managed entries.
    LIBC_NAMESPACE::environ = custom_env;
    ASSERT_EQ(LIBC_NAMESPACE::setenv("ADDED_TO_CUSTOM", "gamma", 1), 0);
    ASSERT_EQ(LIBC_NAMESPACE::getenv("OLD_MANAGED"), nullptr);
    ASSERT_STREQ(LIBC_NAMESPACE::getenv("CUSTOM_A"), "alpha");
    ASSERT_STREQ(LIBC_NAMESPACE::getenv("CUSTOM_B"), "beta");
    ASSERT_STREQ(LIBC_NAMESPACE::getenv("ADDED_TO_CUSTOM"), "gamma");

    // Clear environ before stack-allocated `custom_a`/`custom_b` leave scope.
    LIBC_NAMESPACE::environ = nullptr;
  }

  // Setting environ to nullptr yields an empty environment; unsetenv leaves it
  // null and setenv allocates fresh storage.
  {
    ASSERT_EQ(LIBC_NAMESPACE::getenv("ADDED_TO_CUSTOM"), nullptr);
    ASSERT_EQ(LIBC_NAMESPACE::unsetenv("ABSENT"), 0);
    ASSERT_EQ(LIBC_NAMESPACE::environ, nullptr);

    ASSERT_EQ(LIBC_NAMESPACE::setenv("AFTER_DIRECT_NULL", "ok", 1), 0);
    ASSERT_NE(LIBC_NAMESPACE::environ, nullptr);
    ASSERT_STREQ(LIBC_NAMESPACE::getenv("AFTER_DIRECT_NULL"), "ok");
  }

  return 0;
}
