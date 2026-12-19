//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux macro definitions for <sys/msg.h>.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_MACROS_LINUX_SYS_MSG_MACROS_H
#define LLVM_LIBC_MACROS_LINUX_SYS_MSG_MACROS_H

// msgrcv options
#define MSG_NOERROR 010000
#define MSG_EXCEPT 020000
#define MSG_COPY 040000

// Linux-specific msgctl commands
#define MSG_STAT 11
#define MSG_INFO 12
#define MSG_STAT_ANY 13

#endif // LLVM_LIBC_MACROS_LINUX_SYS_MSG_MACROS_H
