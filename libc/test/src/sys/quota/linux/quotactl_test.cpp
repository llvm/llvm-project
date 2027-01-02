//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for quotactl.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/sys_quota_macros.h"
#include "hdr/types/caddr_t.h"
#include "src/sys/quota/quotactl.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcSysQuotaTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::any_of;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

TEST_F(LlvmLibcSysQuotaTest, SyncAllQuotas) {
  int ret =
      LIBC_NAMESPACE::quotactl(QCMD(Q_SYNC, USRQUOTA), nullptr, 0, nullptr);
  if (ret == -1) {
    ASSERT_THAT(ret, Fails(any_of(ENOSYS, EPERM)));
    return;
  }
  EXPECT_THAT(ret, Succeeds(0));
}

TEST_F(LlvmLibcSysQuotaTest, InvalidCommandFails) {
  EXPECT_THAT(LIBC_NAMESPACE::quotactl(-1, nullptr, 0, nullptr),
              Fails(any_of(EINVAL, ENOSYS, EPERM)));
}

TEST_F(LlvmLibcSysQuotaTest, NonexistentDeviceFails) {
  auto nonexistent = libc_make_test_file_path("nonexistent_quota_device");
  unsigned int fmt = 0;
  EXPECT_THAT(LIBC_NAMESPACE::quotactl(QCMD(Q_GETFMT, USRQUOTA), nonexistent, 0,
                                       reinterpret_cast<caddr_t>(&fmt)),
              Fails(any_of(ENOENT, ENOSYS, EPERM)));
}
