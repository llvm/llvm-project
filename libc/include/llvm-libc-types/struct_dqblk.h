//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Definition of struct dqblk for <sys/quota.h>.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TYPES_STRUCT_DQBLK_H
#define LLVM_LIBC_TYPES_STRUCT_DQBLK_H

struct dqblk {
  __UINT64_TYPE__ dqb_bhardlimit;
  __UINT64_TYPE__ dqb_bsoftlimit;
  __UINT64_TYPE__ dqb_curspace;
  __UINT64_TYPE__ dqb_ihardlimit;
  __UINT64_TYPE__ dqb_isoftlimit;
  __UINT64_TYPE__ dqb_curinodes;
  __UINT64_TYPE__ dqb_btime;
  __UINT64_TYPE__ dqb_itime;
  __UINT32_TYPE__ dqb_valid;
};

#endif // LLVM_LIBC_TYPES_STRUCT_DQBLK_H
