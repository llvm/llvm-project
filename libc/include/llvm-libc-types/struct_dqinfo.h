//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Definition of struct dqinfo for <sys/quota.h>.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TYPES_STRUCT_DQINFO_H
#define LLVM_LIBC_TYPES_STRUCT_DQINFO_H

struct dqinfo {
  __UINT64_TYPE__ dqi_bgrace;
  __UINT64_TYPE__ dqi_igrace;
  __UINT32_TYPE__ dqi_flags;
  __UINT32_TYPE__ dqi_valid;
};

#endif // LLVM_LIBC_TYPES_STRUCT_DQINFO_H
