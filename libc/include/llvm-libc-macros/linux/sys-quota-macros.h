//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux macro definitions for <sys/quota.h>.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_MACROS_LINUX_SYS_QUOTA_MACROS_H
#define LLVM_LIBC_MACROS_LINUX_SYS_QUOTA_MACROS_H

#include <linux/quota.h>

#define dbtob(__num) ((__num) << 10)
#define btodb(__num) ((__num) >> 10)
#define fs_to_dq_blocks(__num, __blksize) (((__num) * (__blksize)) / 1024)

#define QUOTAFILENAME "quota"
#define QUOTAGROUP "staff"

#define NR_DQHASH 43
#define NR_DQUOTS 256

#define MAX_IQ_TIME 604800
#define MAX_DQ_TIME 604800

#define dqoff(__uid)                                                           \
  ((__INT64_TYPE__)((__UINT64_TYPE__)(__uid) * sizeof(struct dqblk)))

#endif // LLVM_LIBC_MACROS_LINUX_SYS_QUOTA_MACROS_H
