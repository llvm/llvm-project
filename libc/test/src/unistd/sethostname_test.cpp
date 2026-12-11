//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "src/__support/libc_errno.h"
#include "src/string/string_utils.h"
#include "src/unistd/gethostname.h"
#include "src/unistd/sethostname.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcSetHostNameTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcSetHostNameTest, SetHostName) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

  char orig_hostname[256] = {};
  ASSERT_THAT(LIBC_NAMESPACE::gethostname(orig_hostname, sizeof(orig_hostname)),
              Succeeds(0));
  size_t orig_len = LIBC_NAMESPACE::internal::string_length(orig_hostname);

  if (LIBC_NAMESPACE::sethostname(orig_hostname, orig_len) == 0) {
    ASSERT_ERRNO_SUCCESS();
    ASSERT_THAT(
        LIBC_NAMESPACE::sethostname(orig_hostname, static_cast<size_t>(-1)),
        Fails(EINVAL));
    ASSERT_THAT(LIBC_NAMESPACE::sethostname(nullptr, 1), Fails(EFAULT));
  } else {
    ASSERT_ERRNO_EQ(EPERM);
    LIBC_NAMESPACE::libc_errno = 0;
  }
}
