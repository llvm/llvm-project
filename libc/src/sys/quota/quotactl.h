//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for quotactl.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_SYS_QUOTA_QUOTACTL_H
#define LLVM_LIBC_SRC_SYS_QUOTA_QUOTACTL_H

#include "hdr/types/caddr_t.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

int quotactl(int op, const char *special, int id, caddr_t addr);

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_SYS_QUOTA_QUOTACTL_H
