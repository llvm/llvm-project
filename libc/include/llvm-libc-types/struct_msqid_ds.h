//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Definition of struct msqid_ds.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TYPES_STRUCT_MSQID_DS_H
#define LLVM_LIBC_TYPES_STRUCT_MSQID_DS_H

#if defined(__linux__)
#include "linux/struct_msqid_ds.h"
#endif

#endif // LLVM_LIBC_TYPES_STRUCT_MSQID_DS_H
