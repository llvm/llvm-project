//===- bolt/runtime/hugify.cpp -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//

#if (defined(__x86_64__) || defined(__aarch64__) || defined(__arm64__)) &&     \
    !defined(__APPLE__)

#include "common.h"

#pragma GCC visibility push(hidden)

// Enables a very verbose logging to stderr useful when debugging
// #define ENABLE_DEBUG

#ifdef ENABLE_DEBUG
#define DEBUG(X)                                                               \
  { X; }
#else
#define DEBUG(X)                                                               \
  {}
#endif

// Function constrains trampoline to _start,
// so we can resume regular execution of the function that we hooked.
extern void __bolt_hugify_start_program();

// The __hot_start and __hot_end symbols set by Bolt. We use them to figure
// out the rage for marking huge pages.
extern uint64_t __hot_start;
extern uint64_t __hot_end;

static void getKernelVersion(uint32_t *Val) {
  // release should be in the format: %d.%d.%d
  // major, minor, release
  struct UtsNameTy UtsName;
  int Ret = __uname(&UtsName);
  const char *Buf = UtsName.release;
  const char *End = Buf + strLen(Buf);
  const char Delims[2][2] = {".", "."};

  for (int i = 0; i < 3; ++i) {
    if (!scanUInt32(Buf, End, Val[i])) {
      return;
    }
    if (i < sizeof(Delims) / sizeof(Delims[0])) {
      const char *Ptr = Delims[i];
      while (*Ptr != '\0') {
        if (*Ptr != *Buf) {
          return;
        }
        ++Ptr;
        ++Buf;
      }
    }
  }
}

/// Check whether the kernel version supports pagecache THP (5.10+).
static bool hasPagecacheTHPKernelVersion() {
  struct KernelVersionTy {
    uint32_t major;
    uint32_t minor;
    uint32_t release;
  };

  KernelVersionTy KernelVersion = {0, 0, 0};

  getKernelVersion((uint32_t *)&KernelVersion);
  return KernelVersion.major >= 6 ||
         (KernelVersion.major == 5 && KernelVersion.minor >= 10);
}

static bool parseVmaHeader(const char *Line, uintptr_t &Start, uintptr_t &End) {
  const char *Dash = Line;
  while (*Dash != '\0' && *Dash != '-')
    ++Dash;
  if (*Dash != '-')
    return false;
  Start = hexToLong(Line, '-');
  if (Start == 0)
    return false;
  End = hexToLong(Dash + 1, ' ');
  return End > Start;
}

/// Check whether the VMA containing \p Addr is reported as THPeligible in
/// /proc/self/smaps. Returns true if eligible or if eligibility cannot be
/// determined (e.g., /proc is unavailable).
static bool isVmaTHPEligible(uintptr_t Addr) {
  int FD = __open("/proc/self/smaps", O_RDONLY, 0);
  if (FD < 0) {
    DEBUG(report("[hugify] cannot open /proc/self/smaps.\n");)
    return true;
  }

  SmapsReader Reader(FD);
  char Line[128];
  bool InTargetVma = false;

  while (Reader.readLine(Line, sizeof(Line))) {
    uintptr_t Start = 0, End = 0;
    if (parseVmaHeader(Line, Start, End)) {
      if (InTargetVma || Start > Addr)
        break;
      InTargetVma = (Start <= Addr && Addr < End);
      continue;
    }

    if (InTargetVma && strnCmp(Line, "THPeligible:", 12) == 0) {
      const char *Ptr = Line + 12;
      while (*Ptr == ' ' || *Ptr == '\t')
        ++Ptr;
      if (*Ptr != '\0')
        return *Ptr == '1';
      break;
    }
  }

  return true;
}

/// Move hot code into an anonymous mapping backed by THP. Used on kernels
/// without pagecache THP support (e.g., < 5.10 or lacking
/// CONFIG_READ_ONLY_THP_FOR_FS).
static void hugifyWithAnonPages(uint8_t *From, uint8_t *To) {
  const size_t Size = To - From;

  uint8_t *Mem = reinterpret_cast<uint8_t *>(
      __mmap(0, Size, 0x3 /* PROT_READ | PROT_WRITE */,
             0x22 /* MAP_PRIVATE | MAP_ANONYMOUS */, -1, 0));

  if (Mem == ((void *)-1) /* MAP_FAILED */) {
    char Msg[] = "[hugify] could not allocate memory for text move\n";
    reportError(Msg, sizeof(Msg));
  }

  DEBUG(reportNumber("[hugify] allocated temporary address: ", (uint64_t)Mem,
                     16);)
  DEBUG(reportNumber("[hugify] allocated size: ", (uint64_t)Size, 16);)

  // Copy the hot code to a temporary location.
  memcpy(Mem, From, Size);

  __prctl(41 /* PR_SET_THP_DISABLE */, 0, 0, 0, 0);
  // Maps out the existing hot code.
  if (__mmap(reinterpret_cast<uint64_t>(From), Size,
             0x3 /* PROT_READ | PROT_WRITE */,
             0x32 /* MAP_FIXED | MAP_ANONYMOUS | MAP_PRIVATE */, -1,
             0) == ((void *)-1) /*MAP_FAILED*/) {
    char Msg[] =
        "[hugify] failed to mmap memory for large page move terminating\n";
    reportError(Msg, sizeof(Msg));
  }

  // Mark the hot code page to be huge page.
  if (__madvise(From, Size, 14 /* MADV_HUGEPAGE */) < 0) {
    char Msg[] = "[hugify] setting MADV_HUGEPAGE is failed\n";
    reportError(Msg, sizeof(Msg));
  }

  // Copy the hot code back.
  memcpy(From, Mem, Size);

  // Change permission back to read-only, ignore failure
  __mprotect(From, Size, 0x5 /* PROT_READ | PROT_EXEC */);

  __munmap(Mem, Size);
}

extern "C" void __bolt_hugify_self_impl() {
  uint8_t *HotStart = (uint8_t *)&__hot_start;
  uint8_t *HotEnd = (uint8_t *)&__hot_end;
  // Make sure the start and end are aligned with huge page address
  const size_t HugePageBytes = 2L * 1024 * 1024;
  uint8_t *From = HotStart - ((intptr_t)HotStart & (HugePageBytes - 1));
  uint8_t *To = HotEnd + (HugePageBytes - 1);
  To -= (intptr_t)To & (HugePageBytes - 1);

  DEBUG(reportNumber("[hugify] hot start: ", (uint64_t)HotStart, 16);)
  DEBUG(reportNumber("[hugify] hot end: ", (uint64_t)HotEnd, 16);)
  DEBUG(reportNumber("[hugify] aligned huge page from: ", (uint64_t)From, 16);)
  DEBUG(reportNumber("[hugify] aligned huge page to: ", (uint64_t)To, 16);)

  if (!hasPagecacheTHPKernelVersion()) {
    DEBUG(report(
              "[hugify] workaround with memory alignment for kernel < 5.10\n");)
    hugifyWithAnonPages(From, To);
    return;
  }

  if (__madvise(From, (To - From), 14 /* MADV_HUGEPAGE */) < 0) {
    char Msg[] = "[hugify] failed to allocate large page\n";
    // TODO: allow user to control the failure behavior.
    reportError(Msg, sizeof(Msg));
  }

  // On kernels < 7.2 without CONFIG_READ_ONLY_THP_FOR_FS (the default on most
  // distributions), or when the filesystem/VMA does not support file-backed
  // THP, madvise(MADV_HUGEPAGE) still returns 0 but khugepaged silently skips
  // collapsing the file-backed .text VMA. Check THPeligible in /proc/self/smaps
  // and fall back to anonymous THP if the VMA is not eligible.
  //
  // Note: THPeligible is also 0 when transparent_hugepage/enabled is [never].
  // Since we cannot tell whether pagecache THP is supported in that case (and
  // THP may be enabled later at runtime), we still fall back as a best-effort
  // attempt to maximize the chance of getting huge pages.
  if (!isVmaTHPEligible((uintptr_t)HotStart)) {
    DEBUG(report("[hugify] file-backed VMA is not THP-eligible, falling back "
                 "to anonymous THP\n");)
    hugifyWithAnonPages(From, To);
  }
}

/// This is hooking ELF's entry, it needs to save all machine state.
#if defined(__aarch64__) || defined(__arm64__)
// The loader can call or jump here. Define the entry in assembly so the
// compiler cannot put its own landing pad or signing instruction first.
asm(".pushsection .text,\"ax\",%progbits\n"
    ".p2align 2\n"
    ".globl __bolt_hugify_self\n"
    ".hidden __bolt_hugify_self\n"
    ".type __bolt_hugify_self,%function\n"
    "__bolt_hugify_self:\n"
    "hint #38\n" // bti jc
    SAVE_ALL "bl __bolt_hugify_self_impl\n" RESTORE_ALL
    "adrp x16, __bolt_hugify_start_program\n"
    "add x16, x16, #:lo12:__bolt_hugify_start_program\n"
    "br x16\n"
    ".size __bolt_hugify_self, .-__bolt_hugify_self\n"
    ".popsection\n");
#else // __x86_64__
extern "C" __attribute((naked)) void __bolt_hugify_self() {
  // clang-format off
  __asm__ __volatile__(SAVE_ALL "call __bolt_hugify_self_impl\n" RESTORE_ALL
                                "jmp __bolt_hugify_start_program\n"
                                :::);
  // clang-format on
}
#endif
#endif
