//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for the Linux tee(2) extension declared in <fcntl.h>.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_FCNTL_TEE_H
#define LLVM_LIBC_SRC_FCNTL_TEE_H

#include "hdr/types/size_t.h"
#include "hdr/types/ssize_t.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

ssize_t tee(int fd_in, int fd_out, size_t len, unsigned int flags);

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_FCNTL_TEE_H
