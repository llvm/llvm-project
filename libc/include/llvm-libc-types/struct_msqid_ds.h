//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Definition of struct msqid_ds matching the Linux LP64 msqid64_ds ABI.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TYPES_STRUCT_MSQID_DS_H
#define LLVM_LIBC_TYPES_STRUCT_MSQID_DS_H

#include "msglen_t.h"
#include "msgqnum_t.h"
#include "pid_t.h"
#include "struct_ipc_perm.h"
#include "time_t.h"

#if defined(__linux__) && defined(__LP64__)
struct msqid_ds {
  struct ipc_perm msg_perm;
  time_t msg_stime;
  time_t msg_rtime;
  time_t msg_ctime;
  msglen_t msg_cbytes;
  msgqnum_t msg_qnum;
  msglen_t msg_qbytes;
  pid_t msg_lspid;
  pid_t msg_lrpid;
  unsigned long __unused4;
  unsigned long __unused5;
};
#else
#error "msqid_ds type not defined for the target platform."
#endif

#endif // LLVM_LIBC_TYPES_STRUCT_MSQID_DS_H
