//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for msgget.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "hdr/sys_ipc_macros.h"
#include "hdr/sys_stat_macros.h"
#include "hdr/types/key_t.h"
#include "src/__support/CPP/scope.h"
#include "src/fcntl/open.h"
#include "src/sys/ipc/ftok.h"
#include "src/sys/msg/msgget.h"
#include "src/unistd/close.h"
#include "src/unistd/syscall.h"
#include "src/unistd/unlink.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

#include <sys/syscall.h>

using namespace LIBC_NAMESPACE::testing::ErrnoSetterMatcher;
using LIBC_NAMESPACE::cpp::scope_exit;
using LlvmLibcMsgGetTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcMsgGetTest, CreatePrivateQueue) {
  int msqid;
  ASSERT_THAT(msqid = LIBC_NAMESPACE::msgget(
                  IPC_PRIVATE, IPC_CREAT | IPC_EXCL | S_IRUSR | S_IWUSR),
              returns(GE(0)).with_errno(EQ(0)));
  EXPECT_THAT(LIBC_NAMESPACE::syscall(SYS_msgctl, msqid, IPC_RMID,
                                      static_cast<void *>(nullptr)),
              Succeeds(0L));
}

TEST_F(LlvmLibcMsgGetTest, KeyedQueueLifecycleAndErrors) {
  const auto test_file = libc_make_test_file_path("msgget.test");
  int fd = LIBC_NAMESPACE::open(test_file, O_CREAT | O_RDWR, S_IRUSR | S_IWUSR);
  ASSERT_GE(fd, 0);
  scope_exit close_and_unlink([&] {
    EXPECT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0));
    EXPECT_THAT(LIBC_NAMESPACE::unlink(test_file), Succeeds(0));
  });

  key_t key = LIBC_NAMESPACE::ftok(test_file, 'm');
  ASSERT_NE(key, static_cast<key_t>(-1));

  EXPECT_THAT(LIBC_NAMESPACE::msgget(key, 0), Fails(ENOENT));

  int msqid;
  ASSERT_THAT(msqid = LIBC_NAMESPACE::msgget(key, IPC_CREAT | IPC_EXCL |
                                                      S_IRUSR | S_IWUSR),
              returns(GE(0)).with_errno(EQ(0)));
  scope_exit remove_queue([&] {
    EXPECT_THAT(LIBC_NAMESPACE::syscall(SYS_msgctl, msqid, IPC_RMID,
                                        static_cast<void *>(nullptr)),
                Succeeds(0L));
  });

  EXPECT_THAT(LIBC_NAMESPACE::msgget(key, 0), Succeeds(msqid));
  EXPECT_THAT(
      LIBC_NAMESPACE::msgget(key, IPC_CREAT | IPC_EXCL | S_IRUSR | S_IWUSR),
      Fails(EEXIST));
}
