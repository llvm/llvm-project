//===-- sanitizer_errno.h ---------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is shared between sanitizers run-time libraries.
//
// Defines errno to avoid including errno.h and its dependencies into sensitive
// files (e.g. interceptors are not supposed to include any system headers).
// It's ok to use errno.h directly when your file already depend on other system
// includes though.
//
//===----------------------------------------------------------------------===//

#ifndef SANITIZER_ERRNO_H
#define SANITIZER_ERRNO_H

#include "sanitizer_errno_codes.h"
#include "sanitizer_platform.h"

#if SANITIZER_FREEBSD || SANITIZER_APPLE
#  define __errno_location __error
#elif SANITIZER_ANDROID || SANITIZER_NETBSD
#  define __errno_location __errno
#elif SANITIZER_SOLARIS
#  define __errno_location ___errno
#elif SANITIZER_WINDOWS
#  define __errno_location _errno
#elif SANITIZER_HAIKU
#  define __errno_location _errnop
#elif SANITIZER_AIX
#  define __errno_location _Errno
#endif

extern "C" int *__errno_location();

#define errno (*__errno_location())

namespace __sanitizer {

// Saves errno on construction and restores it on destruction. Use around
// libc calls that may fail with an unrelated errno on paths that run inside
// user code (e.g. printing a report from an instrumentation callback).
class ScopedPreserveErrno {
 public:
  ScopedPreserveErrno() : saved_errno_(errno) {}
  ~ScopedPreserveErrno() { errno = saved_errno_; }

 private:
  int saved_errno_;

  ScopedPreserveErrno(const ScopedPreserveErrno&) = delete;
  void operator=(const ScopedPreserveErrno&) = delete;
};

}  // namespace __sanitizer

#endif  // SANITIZER_ERRNO_H
