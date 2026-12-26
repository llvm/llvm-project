//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Definition of Linux-only macros from syslog.h.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_MACROS_LINUX_SYSLOG_MACROS_H
#define LLVM_LIBC_MACROS_LINUX_SYSLOG_MACROS_H

// The socket of the system logger.
#define _PATH_LOG "/dev/log"

#endif // LLVM_LIBC_MACROS_LINUX_SYSLOG_MACROS_H
