//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// A socket for the syslog tests to log to
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TEST_SRC_SYSLOG_LINUX_LOG_RECEIVER_H
#define LLVM_LIBC_TEST_SRC_SYSLOG_LINUX_LOG_RECEIVER_H

#include "hdr/sys_socket_macros.h"
#include "hdr/types/size_t.h"
#include "hdr/types/ssize_t.h"
#include "hdr/types/struct_sockaddr_un.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"
#include "src/sys/socket/accept.h"
#include "src/sys/socket/bind.h"
#include "src/sys/socket/listen.h"
#include "src/sys/socket/recv.h"
#include "src/sys/socket/socket.h"
#include "src/syslog/closelog.h"
#include "src/syslog/linux/syslog_internal.h"
#include "src/unistd/close.h"
#include "src/unistd/unlink.h"
#include "test/src/sys/socket/linux/socket_test_support.h"

namespace LIBC_NAMESPACE_DECL {
namespace testing {

// What a test finds at the path of the log. NONE is a system without a log
// daemon.
enum class LogSocket { NONE, DATAGRAM, STREAM };

// Points the log at a socket of the test, so that the test can read what it
// logged, and nothing goes to the log of the system.
class LogReceiver {
  TestDirectoryScope dir_scope;
  const char *path;
  LogSocket kind;
  int fd = -1;
  int stream_fd = -1;

  void open_socket() {
    LIBC_NAMESPACE::unlink(path);
    if (kind != LogSocket::NONE) {
      struct sockaddr_un addr;
      if (!make_sockaddr_un(path, addr))
        __builtin_trap();
      fd = LIBC_NAMESPACE::socket(
          AF_UNIX, kind == LogSocket::STREAM ? SOCK_STREAM : SOCK_DGRAM, 0);
      if (fd < 0 ||
          LIBC_NAMESPACE::bind(fd, reinterpret_cast<struct sockaddr *>(&addr),
                               sizeof(addr)) != 0)
        __builtin_trap();
      if (kind == LogSocket::STREAM && LIBC_NAMESPACE::listen(fd, 1) != 0)
        __builtin_trap();
    }
  }

public:
  explicit LogReceiver(const char *p, LogSocket k = LogSocket::DATAGRAM)
      : path(p), kind(k) {
    open_socket();
    // An open connection would still go to the previous path.
    LIBC_NAMESPACE::closelog();
    syslog_internal::set_log_path(path);
    libc_errno = 0;
  }

  ~LogReceiver() {
    LIBC_NAMESPACE::closelog();
    syslog_internal::set_log_path(nullptr);
    if (stream_fd >= 0)
      LIBC_NAMESPACE::close(stream_fd);
    if (fd >= 0)
      LIBC_NAMESPACE::close(fd);
    LIBC_NAMESPACE::unlink(path);
    libc_errno = 0;
  }

  LogReceiver(const LogReceiver &) = delete;
  LogReceiver &operator=(const LogReceiver &) = delete;

  // Replaces the socket with a new one at the same path, as a daemon that is
  // started again does.
  void restart() {
    LIBC_NAMESPACE::close(fd);
    open_socket();
    libc_errno = 0;
  }

  // Waits for the log to connect. Only for a stream socket.
  bool accept() {
    stream_fd = LIBC_NAMESPACE::accept(fd, nullptr, nullptr);
    return stream_fd >= 0;
  }

  // Returns what has arrived, which is one record for a datagram socket, or an
  // empty view if there is nothing.
  cpp::string_view next(char *buf, size_t cap) {
    ssize_t n = LIBC_NAMESPACE::recv(kind == LogSocket::STREAM ? stream_fd : fd,
                                     buf, cap, MSG_DONTWAIT);
    if (n <= 0) {
      libc_errno = 0;
      return cpp::string_view();
    }
    return cpp::string_view(buf, static_cast<size_t>(n));
  }
};

} // namespace testing
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_TEST_SRC_SYSLOG_LINUX_LOG_RECEIVER_H
