//===--- absolute timeout ---------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_TIME_ABS_TIMEOUT_H
#define LLVM_LIBC_SRC___SUPPORT_TIME_ABS_TIMEOUT_H

#include "hdr/time_macros.h"
#include "hdr/types/struct_timespec.h"
#include "src/__support/CPP/expected.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/time/units.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {
// We use AbsTimeout to remind ourselves that the timeout is an absolute time.
// This is a simple wrapper around the timespec struct that also keeps track of
// whether the time is in realtime or monotonic time.
class AbsTimeout {
  timespec timeout;
  bool realtime_flag;
  LIBC_INLINE constexpr explicit AbsTimeout(timespec ts, bool realtime)
      : timeout(ts), realtime_flag(realtime) {}

public:
  enum class Error { Invalid, BeforeEpoch };
  LIBC_INLINE constexpr const timespec &get_timespec() const { return timeout; }
  LIBC_INLINE constexpr bool is_realtime() const { return realtime_flag; }
  LIBC_INLINE static constexpr cpp::expected<AbsTimeout, Error>
  from_timespec(timespec ts, bool realtime) {
    using namespace time_units;
    if (ts.tv_nsec < 0 || ts.tv_nsec >= 1_s_ns)
      return cpp::unexpected(Error::Invalid);

    // POSIX allows tv_sec to be negative. We interpret this as an expired
    // timeout.
    if (ts.tv_sec < 0)
      return cpp::unexpected(Error::BeforeEpoch);

    return AbsTimeout{ts, realtime};
  }
  LIBC_INLINE static constexpr cpp::expected<AbsTimeout, Error>
  from_realtime(timespec ts) {
    return from_timespec(ts, /*realtime=*/true);
  }
  LIBC_INLINE static constexpr cpp::expected<AbsTimeout, Error>
  from_monotonic(timespec ts) {
    return from_timespec(ts, /*realtime=*/false);
  }
};

class MonotonicTimeout;
LIBC_INLINE MonotonicTimeout to_monotonic_timeout(AbsTimeout timeout);

// Strongly-typed wrapper guaranteeing an AbsTimeout has passed through
// to_monotonic_timeout() in monotonicity.h (normalizing to CLOCK_MONOTONIC
// when clock conversion succeeds, or keeping the original realtime clock
// domain if clock_gettime fails). Keeping construction in monotonicity.h
// avoids clock_conversion / vDSO dependencies in abs_timeout.h.
class MonotonicTimeout {
  AbsTimeout timeout;
  LIBC_INLINE constexpr explicit MonotonicTimeout(AbsTimeout t) : timeout(t) {}
  friend MonotonicTimeout to_monotonic_timeout(AbsTimeout timeout);

public:
  LIBC_INLINE constexpr const timespec &get_timespec() const {
    return timeout.get_timespec();
  }
  LIBC_INLINE constexpr const AbsTimeout &as_abs_timeout() const {
    return timeout;
  }
};
} // namespace internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_TIME_ABS_TIMEOUT_H
