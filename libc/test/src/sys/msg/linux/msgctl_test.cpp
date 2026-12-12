//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for Linux msgctl.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/sys_ipc_macros.h"
#include "hdr/sys_msg_macros.h"
#include "hdr/types/struct_msginfo.h"
#include "hdr/types/struct_msqid_ds.h"
#include "src/sys/msg/msgctl.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::EQ;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::GE;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::returns;

using LlvmLibcSysMsgctlTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcSysMsgctlTest, IpcInfoAndMsgInfoSucceed) {
  struct msginfo info = {};
  ASSERT_THAT(LIBC_NAMESPACE::msgctl(
                  0, IPC_INFO, reinterpret_cast<struct msqid_ds *>(&info)),
              returns(GE(0)).with_errno(EQ(0)));
  EXPECT_GT(info.msgmni, 0);
  EXPECT_GT(info.msgmax, 0);
  EXPECT_GT(info.msgmnb, 0);

  struct msginfo minfo = {};
  ASSERT_THAT(LIBC_NAMESPACE::msgctl(
                  0, MSG_INFO, reinterpret_cast<struct msqid_ds *>(&minfo)),
              returns(GE(0)).with_errno(EQ(0)));
  EXPECT_GT(minfo.msgmni, 0);
}

TEST_F(LlvmLibcSysMsgctlTest, InvalidIdAndCommandFailWithEinval) {
  struct msqid_ds ds = {};
  EXPECT_THAT(LIBC_NAMESPACE::msgctl(-1, IPC_STAT, &ds), Fails(EINVAL));
  EXPECT_THAT(LIBC_NAMESPACE::msgctl(0, -1, nullptr), Fails(EINVAL));
}

TEST_F(LlvmLibcSysMsgctlTest, NullBufferForInfoFailsWithEfault) {
  EXPECT_THAT(LIBC_NAMESPACE::msgctl(0, IPC_INFO, nullptr), Fails(EFAULT));
}
