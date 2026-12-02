//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of the sched_getaffinity function.
///
//===----------------------------------------------------------------------===//

#include "src/sched/sched_getaffinity.h"

#include "hdr/types/cpu_set_t.h"
#include "hdr/types/pid_t.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/span.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/sched_getaffinity.h"
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"
#include "src/string/memory_utils/inline_memset.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(int, sched_getaffinity,
                   (pid_t tid, size_t cpuset_size, cpu_set_t *mask)) {
  auto *dst = static_cast<unsigned char *>(static_cast<void *>(mask));
  ErrorOr<int> ret = linux_syscalls::sched_getaffinity(
      tid, cpp::span<unsigned char>(dst, cpuset_size));
  if (!ret.has_value()) {
    libc_errno = ret.error();
    return -1;
  }

  size_t bytes_written = static_cast<size_t>(*ret);
  if (bytes_written < cpuset_size)
    inline_memset(dst + bytes_written, 0, cpuset_size - bytes_written);
  return 0;
}

} // namespace LIBC_NAMESPACE_DECL
