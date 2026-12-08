//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Definition of Linux struct msginfo for msgctl(IPC_INFO / MSG_INFO).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TYPES_STRUCT_MSGINFO_H
#define LLVM_LIBC_TYPES_STRUCT_MSGINFO_H

#if defined(__linux__)
struct msginfo {
  int msgpool;
  int msgmap;
  int msgmax;
  int msgmnb;
  int msgmni;
  int msgssz;
  int msgtql;
  unsigned short msgseg;
};
#else
#error "msginfo type not defined for the target platform."
#endif

#endif // LLVM_LIBC_TYPES_STRUCT_MSGINFO_H
