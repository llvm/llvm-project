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

#if defined(__GLIBC__)
// glibc >= 2.32 provides async-signal-safe strerrordesc_np(). Declare it weak
// with default visibility so builds against an older glibc sysroot can still
// resolve it at runtime when running on a newer glibc, while falling back
// safely without calling strerror() when it is unavailable.
extern "C" INTERFACE WEAK const char *strerrordesc_np(int Err) NOEXCEPT;
#endif

namespace scudo {

// glibc's strerror() translates the message through gettext, which may call
// malloc(). If that happens while the allocator is being initialized (e.g. the
// initial reservation fails because of RLIMIT_AS), malloc() re-enters the
// allocator and deadlocks on the initialization mutex already held by the same
// thread. On glibc, use strerrordesc_np() if available at runtime, and fall
// back to printing the numeric errno rather than calling strerror().
void appendErrorDescription(ScopedString *Str, int Err) {
#if defined(__GLIBC__)
  if (&strerrordesc_np) {
    if (const char *Desc = strerrordesc_np(Err)) {
      Str->append("%s", Desc);
      return;
    }
  }
  Str->append("errno %d", Err);
#else
  // Other C libraries (e.g. musl, bionic) don't allocate in strerror().
  Str->append("%s", strerror(Err));
#endif
}

// Fatal internal map() error (potentially OOM related).
void NORETURN reportMapError(uptr SizeIfOOM) {
  const int Err = errno;
  ScopedString Error;
  Error.append("Scudo ERROR: internal map failure (error desc=");
  appendErrorDescription(&Error, Err);
  Error.append(")");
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
  Error.append("Scudo ERROR: internal unmap failure (error desc=");
  appendErrorDescription(&Error, Err);
  Error.append(") Addr 0x%zx Size %zu\n", Addr, Size);
  reportRawError(Error.data());
}

void NORETURN reportProtectError(uptr Addr, uptr Size, int Prot) {
  const int Err = errno;
  ScopedString Error;
  Error.append("Scudo ERROR: internal protect failure (error desc=");
  appendErrorDescription(&Error, Err);
  Error.append(") Addr 0x%zx Size %zu Prot %x\n", Addr, Size, Prot);
  reportRawError(Error.data());
}

} // namespace scudo

#endif // SCUDO_LINUX || SCUDO_TRUSTY
