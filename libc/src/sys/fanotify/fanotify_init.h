//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for the fanotify_init function.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_SYS_FANOTIFY_FANOTIFY_INIT_H
#define LLVM_LIBC_SRC_SYS_FANOTIFY_FANOTIFY_INIT_H

#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

int fanotify_init(unsigned int flags, unsigned int event_f_flags);

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_SYS_FANOTIFY_FANOTIFY_INIT_H
