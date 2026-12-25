//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++20
// REQUIRES: can-test-hardening-assertions-extensive
// UNSUPPORTED: no-filesystem, no-tzdb

// XFAIL: libcpp-has-no-experimental-tzdb
// XFAIL: availability-tzdb-missing

// <chrono>
//
// class gps_clock;

// static utc_time<common_type_t<_Duration, seconds>>
// to_utc(const gps_time<_Duration>& t) noexcept;

#include <chrono>

#include "check_assertion.h"

// The function is specified as
//   utc_time<common_type_t<Duration, seconds>>{t.time_since_epoch()} + 315964809s
// When t == t.max() there will be a signed integral overflow (other values too).
int main(int, char**) {
  using namespace std::literals::chrono_literals;
  constexpr std::chrono::seconds offset{315964809};

  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::nanoseconds>::min());
  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::nanoseconds>::max() - offset);
  TEST_LIBCPP_ASSERT_FAILURE(
      std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::nanoseconds>::max() - offset + 1ns),
      "the GPS to UTC conversion would overflow");

  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::microseconds>::min());
  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::microseconds>::max() - offset);
  TEST_LIBCPP_ASSERT_FAILURE(
      std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::microseconds>::max() - offset + 1us),
      "the GPS to UTC conversion would overflow");

  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::milliseconds>::min());
  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::milliseconds>::max() - offset);
  TEST_LIBCPP_ASSERT_FAILURE(
      std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::milliseconds>::max() - offset + 1ms),
      "the GPS to UTC conversion would overflow");

  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_seconds::min());
  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_seconds::max() - offset);
  TEST_LIBCPP_ASSERT_FAILURE(std::chrono::gps_clock::to_utc(std::chrono::gps_seconds::max() - offset + 1s),
                             "the GPS to UTC conversion would overflow");

  // The conversion uses `common_type_t<Duration, seconds>` so types "larger"
  // than seconds are converted to seconds. Types "larger" than seconds are
  // stored in "smaller" integral and the overflow can never occur.

  // Validate the types can never overflow on all current (and future) supported platforms.
  static_assert(std::chrono::gps_time<std::chrono::days>::max() <= std::chrono::gps_seconds::max() - offset);
  static_assert(std::chrono::gps_time<std::chrono::weeks>::max() <= std::chrono::gps_seconds::max() - offset);
  static_assert(std::chrono::gps_time<std::chrono::months>::max() <= std::chrono::gps_seconds::max() - offset);
  static_assert(std::chrono::gps_time<std::chrono::years>::max() <= std::chrono::gps_seconds::max() - offset);

  // Validate the run-time conversion works.
  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::days>::max());
  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::weeks>::max());
  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::months>::max());
  (void)std::chrono::gps_clock::to_utc(std::chrono::gps_time<std::chrono::years>::max());

  return 0;
}
