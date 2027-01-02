//===-- lib/runtime/extensions.cpp ------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// These C-coded entry points with Fortran-mangled names implement legacy
// extensions that will eventually be implemented in Fortran.

#include "flang/Runtime/extensions.h"
#include "flang-rt/runtime/descriptor.h"
#include "flang-rt/runtime/environment.h"
#include "flang-rt/runtime/lock.h"
#include "flang-rt/runtime/terminator.h"
#include "flang-rt/runtime/tools.h"
#include "flang-rt/runtime/unit.h"
#include "flang/Runtime/command.h"
#include "flang/Runtime/entry-names.h"
#include "flang/Runtime/io-api.h"
#include "flang/Runtime/iostat-consts.h"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <limits>
#include <signal.h>
#include <stdlib.h>
#include <thread>

#ifdef _WIN32
#include "flang/Common/windows-include.h"
#include <synchapi.h>

inline void CtimeBuffer(char *buffer, size_t bufsize, const time_t cur_time,
    Fortran::runtime::Terminator terminator) {
  int error{ctime_s(buffer, bufsize, &cur_time)};
  RUNTIME_CHECK(terminator, error == 0);
}
#elif _POSIX_C_SOURCE >= 1 || _XOPEN_SOURCE || _BSD_SOURCE || _SVID_SOURCE || \
    defined(_POSIX_SOURCE)
inline void CtimeBuffer(char *buffer, size_t bufsize, const time_t cur_time,
    Fortran::runtime::Terminator terminator) {
  const char *res{ctime_r(&cur_time, buffer)};
  RUNTIME_CHECK(terminator, res != nullptr);
}
#else
inline void CtimeBuffer(char *buffer, size_t bufsize, const time_t cur_time,
    Fortran::runtime::Terminator terminator) {
  buffer[0] = '\0';
  terminator.Crash("fdate is not supported.");
}
#endif

#ifndef _WIN32
// posix-compliant and has getlogin_r and F_OK
#include <sys/times.h>
#include <unistd.h>
#else
#include <direct.h>
#endif

namespace Fortran::runtime {

#define GFC_RAND_A 16807
#define GFC_RAND_M 2147483647
static unsigned rand_seed = 1;
static Lock rand_seed_lock;

#ifndef _WIN32
// Used by RTNAME(Timef).  Declared at namespace scope so that Lock's
// non-trivial constructor does not require thread-safe-static guards
// (__cxa_guard_acquire/_release), which would introduce a dependency on
// the C++ runtime library.
static Lock timef_lock;
#endif

// Common implementation that could be used for either SECNDS() or DSECNDS(),
// which are defined for float or double.
template <typename T> T SecndsImpl(T *refTime) {
  static_assert(std::is_same<T, float>::value || std::is_same<T, double>::value,
      "T must be float or double");
  constexpr T FAIL_SECNDS{T{-1.0}}; // Failure code for this function
  // Failure code for time functions that return std::time_t
  constexpr std::time_t FAIL_TIME{std::time_t{-1}};
  constexpr std::time_t TIME_UNINITIALIZED{std::time_t{0}};
  if (!refTime) {
    return FAIL_SECNDS;
  }
  std::time_t now{std::time(nullptr)};
  if (now == FAIL_TIME) {
    return FAIL_SECNDS;
  }
  // In case we are using a float result, we can only precisely store
  // 2^24 seconds, which comes out to about 194 days. Thus, need to pick
  // a starting point, which will allow us to keep the time diffs as precise
  // as possible. Given the description of this function, midnight of the
  // current day is the best starting point.
  static std::atomic<std::time_t> startingPoint{TIME_UNINITIALIZED};
  // "Acquire" will give us writes from other threads.
  std::time_t localStartingPoint{startingPoint.load(std::memory_order_acquire)};
  // Initialize startingPoint if we haven't initialized it yet or
  // if we were passed 0.0, which indicates to compute seconds from
  // current day's midnight.
  if (localStartingPoint == TIME_UNINITIALIZED || *refTime == 0.0) {
    // Compute midnight in the current timezone and try to initialize
    // startingPoint with it. If there are any errors during computation,
    // exit with error and hope that the other threads have better luck
    // (or the user retries the call).
    struct tm timeInfo;
#ifdef _WIN32
    if (localtime_s(&timeInfo, &now)) {
#else
    if (!localtime_r(&now, &timeInfo)) {
#endif
      return FAIL_SECNDS;
    }
    // Back to midnight
    timeInfo.tm_hour = 0;
    timeInfo.tm_min = 0;
    timeInfo.tm_sec = 0;
    localStartingPoint = std::mktime(&timeInfo);
    if (localStartingPoint == FAIL_TIME) {
      return FAIL_SECNDS;
    }
    INTERNAL_CHECK(localStartingPoint > TIME_UNINITIALIZED);
    // Attempt to atomically set startingPoint to localStartingPoint
    std::time_t expected{TIME_UNINITIALIZED};
    if (startingPoint.compare_exchange_strong(expected, localStartingPoint,
            std::memory_order_acq_rel, // "Acquire and release" on success
            std::memory_order_acquire)) { // "Acquire" on failure
      // startingPoint was set to localStartingPoint
    } else {
      // startingPoint was already initialized and its value was loaded
      // into `expected`. Discard our precomputed midnight value in favor
      // of the one from startingPoint.
      localStartingPoint = expected;
    }
  }
  double diffStartingPoint{std::difftime(now, localStartingPoint)};
  return static_cast<T>(diffStartingPoint) - *refTime;
}

extern "C" {

gid_t RTNAME(GetGID)() {
#ifdef _WIN32
  // Group IDs don't exist on Windows, return 1 to avoid errors
  return 1;
#else
  return getgid();
#endif
}

uid_t RTNAME(GetUID)() {
#ifdef _WIN32
  // User IDs don't exist on Windows, return 1 to avoid errors
  return 1;
#else
  return getuid();
#endif
}

void GetUsernameEnvVar(const char *envName, char *arg, std::int64_t length) {
  Descriptor name{*Descriptor::Create(
      1, runtime::strlen(envName) + 1, const_cast<char *>(envName), 0)};
  Descriptor value{*Descriptor::Create(1, length, arg, 0)};

  RTNAME(GetEnvVariable)
  (name, &value, nullptr, false, nullptr, __FILE__, __LINE__);
}

namespace io {
// SUBROUTINE FLUSH(N)
//   FLUSH N
// END
void FORTRAN_PROCEDURE_NAME(flush)(const int &unit) {
  Cookie cookie{IONAME(BeginFlush)(unit, __FILE__, __LINE__)};
  IONAME(EndIoStatement)(cookie);
}

void RTNAME(Flush)(int unit) {
  // We set the `unit == -1` on the `flush()` case, so flush all units.
  if (unit < 0) {
    Terminator terminator{__FILE__, __LINE__};
    IoErrorHandler handler{terminator};
    ExternalFileUnit::FlushAll(handler);
    return;
  }
  FORTRAN_PROCEDURE_NAME(flush)(unit);
}
} // namespace io

// CALL FDATE(DATE)
void FORTRAN_PROCEDURE_NAME(fdate)(char *arg, std::int64_t length) {
  // Day Mon dd hh:mm:ss yyyy\n\0 is 26 characters, e.g.
  // Tue May 26 21:51:03 2015\n\0
  char str[26];
  // Insufficient space, fill with spaces and return.
  if (length < 24) {
    runtime::memset(arg, ' ', length);
    return;
  }

  Terminator terminator{__FILE__, __LINE__};
  std::time_t current_time;
  std::time(&current_time);
  CtimeBuffer(str, sizeof(str), current_time, terminator);

  // Pad space on the last two byte `\n\0`, start at index 24 included.
  CopyAndPad(arg, str, length, 24);
}

std::intptr_t RTNAME(Malloc)(std::size_t size) {
  return reinterpret_cast<std::intptr_t>(std::malloc(size));
}

// RESULT = IARGC()
std::int32_t FORTRAN_PROCEDURE_NAME(iargc)() { return RTNAME(ArgumentCount)(); }

// CALL GETARG(N, ARG)
void FORTRAN_PROCEDURE_NAME(getarg)(
    std::int32_t &n, char *arg, std::int64_t length) {
  Descriptor value{*Descriptor::Create(1, length, arg, 0)};
  (void)RTNAME(GetCommandArgument)(
      n, &value, nullptr, nullptr, __FILE__, __LINE__);
}

// CALL GETLOG(USRNAME)
void FORTRAN_PROCEDURE_NAME(getlog)(char *arg, std::int64_t length) {
#if _REENTRANT || _POSIX_C_SOURCE >= 199506L
  if (length >= 1 && getlogin_r(arg, length) == 0) {
    auto loginLen{runtime::strlen(arg)};
    runtime::memset(
        arg + loginLen, ' ', static_cast<std::size_t>(length) - loginLen);
    return;
  }
#endif
#if _WIN32
  GetUsernameEnvVar("USERNAME", arg, length);
#else
  GetUsernameEnvVar("LOGNAME", arg, length);
#endif
}

void RTNAME(Free)(std::intptr_t ptr) {
  std::free(reinterpret_cast<void *>(ptr));
}

std::int64_t RTNAME(Signal)(std::int64_t number, void (*handler)(int)) {
  // using auto for portability:
  // on Windows, this is a void *
  // on POSIX, this has the same type as handler
  auto result = signal(number, handler);

  // GNU defines the intrinsic as returning an integer, not a pointer. So we
  // have to reinterpret_cast
  return static_cast<int64_t>(reinterpret_cast<std::uintptr_t>(result));
}

// CALL SLEEP(SECONDS)
void RTNAME(Sleep)(std::int64_t seconds) {
  // ensure that conversion to unsigned makes sense,
  // sleep(0) is an immidiate return anyway
  if (seconds < 1) {
    return;
  }
#if _WIN32
  Sleep(seconds * 1000);
#else
  sleep(seconds);
#endif
}

// TODO: not supported on Windows
#ifndef _WIN32
std::int64_t FORTRAN_PROCEDURE_NAME(access)(const char *name,
    std::int64_t nameLength, const char *mode, std::int64_t modeLength) {
  std::int64_t ret{-1};
  if (nameLength <= 0 || modeLength <= 0 || !name || !mode) {
    return ret;
  }

  // ensure name is null terminated
  char *newName{nullptr};
  if (name[nameLength - 1] != '\0') {
    newName = static_cast<char *>(std::malloc(nameLength + 1));
    runtime::memcpy(newName, name, nameLength);
    newName[nameLength] = '\0';
    name = newName;
  }

  // calculate mode
  bool read{false};
  bool write{false};
  bool execute{false};
  bool exists{false};
  int imode{0};

  for (std::int64_t i = 0; i < modeLength; ++i) {
    switch (mode[i]) {
    case 'r':
      read = true;
      break;
    case 'w':
      write = true;
      break;
    case 'x':
      execute = true;
      break;
    case ' ':
      exists = true;
      break;
    default:
      // invalid mode
      goto cleanup;
    }
  }
  if (!read && !write && !execute && !exists) {
    // invalid mode
    goto cleanup;
  }

  if (!read && !write && !execute) {
    imode = F_OK;
  } else {
    if (read) {
      imode |= R_OK;
    }
    if (write) {
      imode |= W_OK;
    }
    if (execute) {
      imode |= X_OK;
    }
  }
  ret = access(name, imode);

cleanup:
  if (newName) {
    free(newName);
  }
  return ret;
}
#endif

// CHDIR(DIR)
int RTNAME(Chdir)(const char *name, std::int64_t nameLength,
    const char *sourceFile, int line) {
  if (!name || nameLength < 0) {
    return EINVAL;
  }

  Terminator terminator{sourceFile, line};
  auto pathLength{TrimTrailingSpaces(name, nameLength)};
  auto path{SaveDefaultCharacter(name, pathLength, terminator)};

  int status{0};

// chdir alias seems to be deprecated on Windows.
#ifndef _WIN32
  if (chdir(path.get()) != 0) {
    status = errno;
  }
#else
  if (_chdir(path.get()) != 0) {
    status = errno;
  }
#endif
  return status;
}

int FORTRAN_PROCEDURE_NAME(hostnm)(char *hn, int length) {
  std::int32_t status{0};

  if (!hn || length < 0) {
    return EINVAL;
  }

#ifdef _WIN32
  DWORD dwSize{static_cast<DWORD>(length)};

  // Note: Winsock has gethostname(), but use Win32 API GetComputerNameEx(),
  // in order to avoid adding dependency on Winsock.
  if (!GetComputerNameExA(ComputerNameDnsHostname, hn, &dwSize)) {
    status = GetLastError();
  }
#else
  if (gethostname(hn, length) < 0) {
    status = errno;
  }
#endif

  if (status == 0) {
    // Find zero terminator and fill the string from the
    // zero terminator to the end with spaces
    char *str_end{hn + length};
    char *str_zero{std::find(hn, str_end, '\0')};
    std::fill(str_zero, str_end, ' ');
  }

  return status;
}

int FORTRAN_PROCEDURE_NAME(ierrno)() { return errno; }

void FORTRAN_PROCEDURE_NAME(qsort)(int *array, int *len, int *isize,
    int (*compar)(const void *, const void *)) {
  qsort(array, *len, *isize, compar);
}

// PERROR(STRING)
void RTNAME(Perror)(const char *str) { perror(str); }

// GNU extension function SECNDS(refTime)
float FORTRAN_PROCEDURE_NAME(secnds)(float *refTime) {
  return SecndsImpl(refTime);
}

float RTNAME(Secnds)(float *refTime, const char *sourceFile, int line) {
  Terminator terminator{sourceFile, line};
  RUNTIME_CHECK(terminator, refTime != nullptr);
  return FORTRAN_PROCEDURE_NAME(secnds)(refTime);
}

// PGI extension function DSECNDS(refTime)
double FORTRAN_PROCEDURE_NAME(dsecnds)(double *refTime) {
  return SecndsImpl(refTime);
}

double RTNAME(Dsecnds)(double *refTime, const char *sourceFile, int line) {
  Terminator terminator{sourceFile, line};
  RUNTIME_CHECK(terminator, refTime != nullptr);
  return FORTRAN_PROCEDURE_NAME(dsecnds)(refTime);
}

// GNU extension function TIME()
std::int64_t RTNAME(time)() { return time(nullptr); }

// Extension function TIMEF().
// By default, it returns number of seconds that have elapsed since the first
// time TIMEF was called. For the first call, it returns 0.
// FLANG_TIMEF_IN_MILLISECONDS=1 sets the resolution to milliseconds.
double RTNAME(Timef)() {
#ifndef _WIN32
  // posix-compliant
  static clock_t start = static_cast<clock_t>(-1);
  static long ticks_per_sec = 0;
  static bool isInit{false};

  struct tms b;
  clock_t current;
  double duration;
  {
    CriticalSection critical{timef_lock};
    if (ticks_per_sec <= 0) {
      ticks_per_sec = sysconf(_SC_CLK_TCK);
      if (ticks_per_sec <= 0)
        return 0.0;
    }

    if (times(&b) == static_cast<clock_t>(-1)) {
      return 0.0;
    }

    current = b.tms_utime + b.tms_stime;

    if (!isInit) {
      isInit = true;
      start = current;
      return 0.0;
    }
    if (Fortran::runtime::executionEnvironment.timefInMillisec) {
      duration =
          (static_cast<double>(current - start) * 1000.0) / ticks_per_sec;
    } else {
      duration = static_cast<double>(current - start) / ticks_per_sec;
    }

    return duration;
  }
#else
  // TODO: Windows implementation.
  return 0.0;
#endif
}

// MCLOCK: returns accumulated CPU time in ticks
std::int32_t FORTRAN_PROCEDURE_NAME(mclock)() { return std::clock(); }

static void _internal_srand(int seed) { rand_seed = seed ? seed : 123459876; }

// IRAND(I)
int RTNAME(Irand)(int *i) {
  int j;
  if (i)
    j = *i;
  else
    j = 0;

  rand_seed_lock.Take();
  switch (j) {
  case 0:
    break;
  case 1:
    _internal_srand(0);
    break;
  default:
    _internal_srand(j);
    break;
  }

  rand_seed = GFC_RAND_A * rand_seed % GFC_RAND_M;
  j = (int)rand_seed;
  rand_seed_lock.Drop();
  return j;
}

// RAND(I)
float RTNAME(Rand)(int *i, const char *sourceFile, int line) {
  unsigned mask = 0;
  constexpr int radix = common::numeric_limits<float>::radix;
  constexpr int digits = common::numeric_limits<float>::digits;
  if constexpr (radix == 2) {
    mask = ~(unsigned)0u << (32 - digits + 1);
  } else {
    Terminator terminator{sourceFile, line};
    terminator.Crash("Radix unknown value.");
  }
  return ((unsigned)(RTNAME(Irand)(i) - 1) & mask) * (float)0x1.p-31f;
}

// SRAND(SEED)
void FORTRAN_PROCEDURE_NAME(srand)(int *seed) {
  rand_seed_lock.Take();
  _internal_srand(*seed);
  rand_seed_lock.Drop();
}

void RTNAME(ShowDescriptor)(const Fortran::runtime::Descriptor *descr) {
  if (descr) {
    descr->Dump(stderr, /*dumpRawType=*/false);
  } else {
    std::fprintf(stderr, "NULL\n");
  }
}

// Extension procedures related to I/O

namespace io {
std::int32_t RTNAME(Fseek)(int unitNumber, std::int64_t zeroBasedPos,
    int whence, const char *sourceFileName, int lineNumber) {
  Terminator terminator{sourceFileName, lineNumber};
  if (ExternalFileUnit *
      unit{ExternalFileUnit::LookUp(unitNumber, terminator)}) {
    IoErrorHandler handler{terminator};
    if (unit->Fseek(
            zeroBasedPos, static_cast<enum FseekWhence>(whence), handler)) {
      return IostatOk;
    } else {
      return IostatCannotReposition;
    }
  } else {
    return IostatBadUnitNumber;
  }
}

std::int64_t RTNAME(Ftell)(int unitNumber) {
  Terminator terminator{__FILE__, __LINE__};
  if (ExternalFileUnit *
      unit{ExternalFileUnit::LookUp(unitNumber, terminator)}) {
    return unit->InquirePos() - 1; // zero-based result
  } else {
    return -1;
  }
}

std::int32_t FORTRAN_PROCEDURE_NAME(fnum)(const int &unitNumber) {
  Terminator terminator{__FILE__, __LINE__};
  if (ExternalFileUnit *
      unit{ExternalFileUnit::LookUp(unitNumber, terminator)}) {
    return unit->fd();
  } else {
    return -1;
  }
}

} // namespace io
} // extern "C"
} // namespace Fortran::runtime
