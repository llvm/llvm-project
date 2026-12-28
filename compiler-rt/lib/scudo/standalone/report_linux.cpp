//===-- report_linux.cpp ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "platform.h"

#if SCUDO_LINUX || SCUDO_TRUSTY

#include "common.h"
#include "internal_defs.h"
#include "report.h"
#include "report_linux.h"
#include "string_utils.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#if SCUDO_ANDROID
#define SCUDO_HAS_STRERRORDESC_NP
#else
// __GLIBC_PREREQ is only defined by glibc, so it can't be used in the same #if
// as the defined(__GLIBC__) check.
#if defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 32)
#define SCUDO_HAS_STRERRORDESC_NP
#endif
#endif
#endif

namespace scudo {

// The strerror function might allocate memory and cause a deadlock. If
// available, use strerrordesc_np which is async safe on tested OSes.
// If the function is not available, simply append a string of the number.
// This deadlock can occur if, while the allocator is being initialized, a
// mmap fails (e.g. the initial reservation fails because of RLIMIT_AS),
// malloc() re-enters the allocator while holding the initialization mutex
// by the same thread.
void appendErrorDescription(ScopedString *ErrorStr, int Err) {
#ifdef SCUDO_HAS_STRERRORDESC_NP
  ErrorStr->append("(error desc=%s)", strerrordesc_np(Err));
#elif SCUDO_TRUSTY
  // Trusty has a non-allocating strerror, so use that.
  ErrorStr->append("(error desc=%s)", strerror(Err));
#else
  ErrorStr->append("(errno=%d)", Err);
#endif
}

// Fatal internal map() error (potentially OOM related).
void NORETURN reportMapError(uptr SizeIfOOM) {
  const int Err = errno;
  ScopedString Error;
  Error.append("Scudo ERROR: internal map failure ");
  appendErrorDescription(&Error, Err);
  if (SizeIfOOM)
    Error.append(" requesting %zuKB", SizeIfOOM >> 10);
  Error.append("\n");
  reportRawError(Error.data());
}

void NORETURN reportMapFixedError(uptr ExpectedAddr, uptr RequestedAddr) {
  ScopedString Error;
  Error.append("Scudo ERROR: internal map failure using fixed address "
               "(expected: 0x%zx requested: 0x%zx)\n",
               ExpectedAddr, RequestedAddr);
  reportRawError(Error.data());
}

void NORETURN reportUnmapError(uptr Addr, uptr Size) {
  const int Err = errno;
  ScopedString Error;
  Error.append("Scudo ERROR: internal unmap failure ");
  appendErrorDescription(&Error, Err);
  Error.append(" Addr 0x%zx Size %zu\n", Addr, Size);
  reportRawError(Error.data());
}

void NORETURN reportProtectError(uptr Addr, uptr Size, int Prot) {
  const int Err = errno;
  ScopedString Error;
  Error.append("Scudo ERROR: internal protect failure ");
  appendErrorDescription(&Error, Err);
  Error.append(" Addr 0x%zx Size %zu Prot %x\n", Addr, Size, Prot);
  reportRawError(Error.data());
}

} // namespace scudo

#endif // SCUDO_LINUX || SCUDO_TRUSTY
