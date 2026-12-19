//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// The connection to the system logger.
///
//===----------------------------------------------------------------------===//

#include "src/syslog/linux/log_connection.h"

#include "hdr/sys_socket_macros.h"
#include "hdr/types/size_t.h"
#include "hdr/types/socklen_t.h"
#include "hdr/types/struct_sockaddr.h"
#include "hdr/types/struct_sockaddr_un.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/close.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/connect.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/sendto.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/socket.h"

namespace LIBC_NAMESPACE_DECL {
namespace syslog_internal {

namespace {

int open_socket(const char *path, int type) {
  ErrorOr<int> fd = linux_syscalls::socket(AF_UNIX, type | SOCK_CLOEXEC, 0);
  if (!fd)
    return -1;
  struct sockaddr_un addr = {};
  addr.sun_family = AF_UNIX;
  for (size_t i = 0; path[i] != '\0' && i + 1 < sizeof(addr.sun_path); ++i)
    addr.sun_path[i] = path[i];
  if (!linux_syscalls::connect(*fd, reinterpret_cast<struct sockaddr *>(&addr),
                               static_cast<socklen_t>(sizeof(addr)))) {
    linux_syscalls::close(*fd);
    return -1;
  }
  return *fd;
}

} // namespace

bool LogConnection::connect() {
  if (fd >= 0)
    return true;
  // The daemon usually listens on a datagram socket, but may use a stream one.
  is_stream = false;
  fd = open_socket(path, SOCK_DGRAM);
  if (fd < 0) {
    fd = open_socket(path, SOCK_STREAM);
    is_stream = fd >= 0;
  }
  return fd >= 0;
}

void LogConnection::disconnect() {
  if (fd >= 0)
    linux_syscalls::close(fd);
  fd = -1;
}

bool LogConnection::send(cpp::string_view record) {
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (!connect())
      return false;
    const size_t length = record.size() + (is_stream ? 1 : 0);
    if (linux_syscalls::sendto(fd, record.data(), length, MSG_NOSIGNAL, nullptr,
                               0))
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
