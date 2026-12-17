//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for setdomainname.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/limits.h"
#include "src/unistd/setdomainname.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::any_of;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LlvmLibcSetdomainnameTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcSetdomainnameTest, NullPointer) {
  // Pointer is forwarded directly to the kernel, which returns EPERM without
  // CAP_SYS_ADMIN or EFAULT when privileged.
  EXPECT_THAT(LIBC_NAMESPACE::setdomainname(nullptr, 1),
              Fails(any_of(EFAULT, EPERM)));
}

TEST_F(LlvmLibcSetdomainnameTest, LengthOverflow) {
  constexpr size_t OVER_INT_MAX =
      static_cast<size_t>(LIBC_NAMESPACE::cpp::numeric_limits<int>::max()) + 1;
  EXPECT_THAT(LIBC_NAMESPACE::setdomainname(nullptr, OVER_INT_MAX),
              Fails(EINVAL));

  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    constexpr size_t LARGE_LEN = static_cast<size_t>(uint64_t(1) << 32) + 1;
    EXPECT_THAT(LIBC_NAMESPACE::setdomainname(nullptr, LARGE_LEN),
                Fails(EINVAL));
  }
}
