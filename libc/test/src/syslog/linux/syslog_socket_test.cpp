//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for what syslog sends to the system logger.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/syslog_macros.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/libc_errno.h"
#include "src/syslog/closelog.h"
#include "src/syslog/openlog.h"
#include "src/syslog/setlogmask.h"
#include "src/syslog/syslog.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/Test.h"
#include "test/src/syslog/linux/log_receiver.h"

using LIBC_NAMESPACE::cpp::scope_exit;
using LIBC_NAMESPACE::cpp::string_view;
using LIBC_NAMESPACE::testing::LogReceiver;
using LIBC_NAMESPACE::testing::LogSocket;

using LlvmLibcSyslogSocketTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

static constexpr const char *SOCKET_NAME = "syslog_socket_test.sock";
static constexpr size_t BUFFER_SIZE = 4096;

TEST_F(LlvmLibcSyslogSocketTest, DropsMessagesWithoutADaemon) {
  LogReceiver log(SOCKET_NAME, LogSocket::NONE);
  LIBC_NAMESPACE::openlog("libc_test", LOG_PID, LOG_USER);
  LIBC_NAMESPACE::syslog(LOG_ERR, "message with args %d %s", 1, "two");
  LIBC_NAMESPACE::closelog();
}

TEST_F(LlvmLibcSyslogSocketTest, SendsARecordToADatagramSocket) {
  LogReceiver log(SOCKET_NAME);
  LIBC_NAMESPACE::openlog("libc_test", LOG_PID, LOG_DAEMON);

  LIBC_NAMESPACE::syslog(LOG_ERR, "message with args %d %s", 1, "two");
  char buf[BUFFER_SIZE];
  string_view record = log.next(buf, sizeof(buf));
  EXPECT_TRUE(record.starts_with("<27>"));
  EXPECT_TRUE(record.ends_with("]: message with args 1 two"));
}

TEST_F(LlvmLibcSyslogSocketTest, EndsARecordOnAStreamSocketWithANullByte) {
  LogReceiver log(SOCKET_NAME, LogSocket::STREAM);
  LIBC_NAMESPACE::openlog("libc_test", LOG_NDELAY, LOG_USER);
  ASSERT_TRUE(log.accept());

  LIBC_NAMESPACE::syslog(LOG_ERR, "first");
  LIBC_NAMESPACE::syslog(LOG_ERR, "second");
  char buf[BUFFER_SIZE];
  string_view records = log.next(buf, sizeof(buf));
  const size_t end = records.find_first_of('\0');
  ASSERT_NE(end, string_view::npos);
  EXPECT_TRUE(records.substr(0, end).ends_with("libc_test: first"));
  EXPECT_TRUE(records.ends_with(string_view("libc_test: second\0", 18)));
}

TEST_F(LlvmLibcSyslogSocketTest, ConnectsAgainIfTheDaemonRestarted) {
  LogReceiver log(SOCKET_NAME);
  char buf[BUFFER_SIZE];
  LIBC_NAMESPACE::syslog(LOG_ERR, "before");
  EXPECT_TRUE(log.next(buf, sizeof(buf)).ends_with(": before"));

  // The connection is still open, to a socket that is not there any more.
  log.restart();
  LIBC_NAMESPACE::syslog(LOG_ERR, "after");
  EXPECT_TRUE(log.next(buf, sizeof(buf)).ends_with(": after"));
}

TEST_F(LlvmLibcSyslogSocketTest, DropsTheEndOfALongMessage) {
  LogReceiver log(SOCKET_NAME);
  LIBC_NAMESPACE::syslog(LOG_ERR, "%4000d", 1);
  char buf[BUFFER_SIZE];
  EXPECT_EQ(log.next(buf, sizeof(buf)).size(), size_t(2047));
}

TEST_F(LlvmLibcSyslogSocketTest, UsesTheFacilityOfTheMessage) {
  LogReceiver log(SOCKET_NAME);
  LIBC_NAMESPACE::openlog("libc_test", 0, LOG_DAEMON);
  LIBC_NAMESPACE::syslog(LOG_USER | LOG_INFO, "facility %s", "given");
  char buf[BUFFER_SIZE];
  EXPECT_TRUE(log.next(buf, sizeof(buf)).starts_with("<14>"));
}

#ifndef LIBC_COPT_PRINTF_DISABLE_STRERROR
TEST_F(LlvmLibcSyslogSocketTest, FormatsErrno) {
  LogReceiver log(SOCKET_NAME);
  libc_errno = ENOENT;
  LIBC_NAMESPACE::syslog(LOG_INFO, "errno: %m");
  ASSERT_ERRNO_EQ(ENOENT);
  char buf[BUFFER_SIZE];
  EXPECT_TRUE(
      log.next(buf, sizeof(buf)).ends_with("errno: No such file or directory"));
}
#endif // LIBC_COPT_PRINTF_DISABLE_STRERROR

TEST_F(LlvmLibcSyslogSocketTest, DropsMaskedMessages) {
  LogReceiver log(SOCKET_NAME);
  const int old_mask = LIBC_NAMESPACE::setlogmask(LOG_UPTO(LOG_ERR));
  scope_exit restore_mask([&] { LIBC_NAMESPACE::setlogmask(old_mask); });
  LIBC_NAMESPACE::openlog("libc_test", 0, LOG_USER);
  LIBC_NAMESPACE::syslog(LOG_DEBUG, "dropped");
  LIBC_NAMESPACE::syslog(LOG_ERR, "kept");

  char buf[BUFFER_SIZE];
  EXPECT_TRUE(log.next(buf, sizeof(buf)).ends_with("libc_test: kept"));
  EXPECT_EQ(log.next(buf, sizeof(buf)).size(), size_t(0));
}
