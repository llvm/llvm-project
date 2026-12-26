//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of the connection to the system logger.
///
//===----------------------------------------------------------------------===//

#include "src/syslog/linux/log_connection.h"

#include "hdr/errno_macros.h"
#include "hdr/sys_socket_macros.h"
#include "hdr/syslog_macros.h"
#include "hdr/types/size_t.h"
#include "hdr/types/ssize_t.h"
#include "hdr/types/struct_sockaddr.h"
#include "hdr/types/struct_sockaddr_un.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/close.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/connect.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/sendto.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/socket.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/config.h"
#include "src/string/memory_utils/inline_memcpy.h"

namespace LIBC_NAMESPACE_DECL {
namespace syslog_internal {

static ErrorOr<int> open_socket(cpp::string_view path, int type) {
  struct sockaddr_un addr = {};
  addr.sun_family = AF_UNIX;
  if (path.size() >= sizeof(addr.sun_path))
    return Error(ENAMETOOLONG);
  inline_memcpy(addr.sun_path, path.data(), path.size());

  ErrorOr<int> fd = linux_syscalls::socket(AF_UNIX, type | SOCK_CLOEXEC, 0);
  if (!fd)
    return fd;
  auto connected = linux_syscalls::connect(
      *fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr));
  if (!connected) {
    linux_syscalls::close(*fd);
    return Error(connected.error());
  }
  return fd;
}

// Sends all of `data`, which a stream socket may take in parts.
static bool send_all(int fd, cpp::string_view data) {
  while (!data.empty()) {
    ErrorOr<ssize_t> sent = linux_syscalls::sendto(fd, data.data(), data.size(),
                                                   MSG_NOSIGNAL, nullptr, 0);
    if (sent)
      data.remove_prefix(static_cast<size_t>(*sent));
    else if (sent.error() != EINTR)
      return false;
  }
  return true;
}

ErrorOr<int> LogConnection::connect() {
  if (fd >= 0)
    return fd;
  // The daemon usually listens on a datagram socket, but may use a stream one.
  is_stream = false;
  ErrorOr<int> opened = open_socket(path, SOCK_DGRAM);
  if (!opened) {
    is_stream = true;
    opened = open_socket(path, SOCK_STREAM);
  }
  if (opened)
    fd = *opened;
  return opened;
}

void LogConnection::disconnect() {
  if (fd >= 0)
    linux_syscalls::close(fd);
  fd = -1;
}

bool LogConnection::send(cpp::string_view record) {
  constexpr int ATTEMPTS = 2;
  for (int attempt = 0; attempt < ATTEMPTS; ++attempt) {
    ErrorOr<int> socket = connect();
    if (!socket)
      return false;
    // The null byte separates the records on a stream. A datagram is one
    // record, so it does not need the byte.
    if (send_all(*socket,
                 is_stream ? record : record.substr(0, record.size() - 1)))
      return true;
    disconnect();
  }
  return false;
}

void LogConnection::set_path(const char *new_path) {
  disconnect();
  path = new_path == nullptr ? _PATH_LOG : new_path;
}

} // namespace syslog_internal
} // namespace LIBC_NAMESPACE_DECL
