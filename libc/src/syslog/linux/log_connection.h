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

  bool connect();
  void disconnect();

  // Sends one record, reconnecting to a daemon that has been restarted.
  // |record| must be followed by a null byte, which ends the record on a
  // stream socket.
  bool send(cpp::string_view record);

  // A null path restores the system's.
  void set_path(const char *new_path);
};

} // namespace syslog_internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_SYSLOG_LINUX_LOG_CONNECTION_H
