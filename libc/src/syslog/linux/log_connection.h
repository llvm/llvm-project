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

#ifndef LLVM_LIBC_SRC_SYSLOG_LINUX_LOG_CONNECTION_H
#define LLVM_LIBC_SRC_SYSLOG_LINUX_LOG_CONNECTION_H

#include "hdr/syslog_macros.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {
namespace syslog_internal {

// Not synchronized: the caller serializes access.
class LogConnection {
  const char *path = _PATH_LOG;
  int fd = -1;
  bool is_stream = false;

public:
  LIBC_INLINE constexpr LogConnection() = default;

  // Returns the socket, which is opened if it was not open.
  ErrorOr<int> connect();
  void disconnect();

  // Sends one record, whose last byte is a null byte. If this fails, it
  // connects again, because the daemon may have restarted. Returns false if the
  // record was not sent.
  bool send(cpp::string_view record);

  // A null path restores the default.
  void set_path(const char *new_path);
};

} // namespace syslog_internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_SYSLOG_LINUX_LOG_CONNECTION_H
