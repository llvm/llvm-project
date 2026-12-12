//===-- unit tests for linux's timeout utilities --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/time_macros.h"
#include "hdr/types/clockid_t.h"
#include "src/__support/CPP/expected.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/time/abs_timeout.h"
#include "src/__support/time/clock_conversion.h"
#include "src/__support/time/monotonicity.h"
#include "test/UnitTest/Test.h"

template <class T, class E>
using expected = LIBC_NAMESPACE::cpp::expected<T, E>;
using AbsTimeout = LIBC_NAMESPACE::internal::AbsTimeout;
using MonotonicTimeout = LIBC_NAMESPACE::internal::MonotonicTimeout;

TEST(LlvmLibcSupportLinuxTimeoutTest, NegativeSecond) {
  timespec ts = {-1, 0};
  expected<AbsTimeout, AbsTimeout::Error> result =
      AbsTimeout::from_timespec(ts, false);
  ASSERT_FALSE(result.has_value());
  ASSERT_EQ(result.error(), AbsTimeout::Error::BeforeEpoch);
}
TEST(LlvmLibcSupportLinuxTimeoutTest, OverflowNano) {
  using namespace LIBC_NAMESPACE::time_units;
  timespec ts = {0, 2_s_ns};
  expected<AbsTimeout, AbsTimeout::Error> result =
      AbsTimeout::from_timespec(ts, false);
  ASSERT_FALSE(result.has_value());
  ASSERT_EQ(result.error(), AbsTimeout::Error::Invalid);
}
TEST(LlvmLibcSupportLinuxTimeoutTest, UnderflowNano) {
  timespec ts = {0, -1};
  expected<AbsTimeout, AbsTimeout::Error> result =
      AbsTimeout::from_timespec(ts, false);
  ASSERT_FALSE(result.has_value());
  ASSERT_EQ(result.error(), AbsTimeout::Error::Invalid);
}
TEST(LlvmLibcSupportLinuxTimeoutTest, FactoryHelpers) {
  constexpr timespec VALID_TS = {42, 123};
  constexpr auto RT = AbsTimeout::from_realtime(VALID_TS);
  static_assert(RT.has_value() && RT->is_realtime());
  ASSERT_TRUE(RT.has_value());
  EXPECT_TRUE(RT->is_realtime());
  EXPECT_EQ(RT->get_timespec().tv_sec, static_cast<time_t>(42));
  EXPECT_EQ(RT->get_timespec().tv_nsec,
            static_cast<decltype(RT->get_timespec().tv_nsec)>(123));

  constexpr auto MONO = AbsTimeout::from_monotonic(VALID_TS);
  static_assert(MONO.has_value() && !MONO->is_realtime());
  ASSERT_TRUE(MONO.has_value());
  EXPECT_FALSE(MONO->is_realtime());

  constexpr auto INVALID = AbsTimeout::from_realtime(timespec{0, -1});
  static_assert(!INVALID.has_value() &&
                INVALID.error() == AbsTimeout::Error::Invalid);
  EXPECT_FALSE(INVALID.has_value());

  constexpr auto BEFORE_EPOCH = AbsTimeout::from_monotonic(timespec{-1, 0});
  static_assert(!BEFORE_EPOCH.has_value() &&
                BEFORE_EPOCH.error() == AbsTimeout::Error::BeforeEpoch);
  EXPECT_FALSE(BEFORE_EPOCH.has_value());
}
TEST(LlvmLibcSupportLinuxTimeoutTest, NoChangeIfClockIsMonotonic) {
  timespec ts = {10000, 0};
  expected<AbsTimeout, AbsTimeout::Error> result =
      AbsTimeout::from_monotonic(ts);
  ASSERT_TRUE(result.has_value());
  ensure_monotonicity(*result);
  ASSERT_FALSE(result->is_realtime());
  ASSERT_EQ(result->get_timespec().tv_sec, static_cast<time_t>(10000));
  ASSERT_EQ(result->get_timespec().tv_nsec,
            static_cast<decltype(result->get_timespec().tv_nsec)>(0));
}
TEST(LlvmLibcSupportLinuxTimeoutTest, ValidAfterConversion) {
  timespec ts{};
  ASSERT_TRUE(
      LIBC_NAMESPACE::internal::clock_gettime(CLOCK_REALTIME, &ts).has_value());
  expected<AbsTimeout, AbsTimeout::Error> result =
      AbsTimeout::from_realtime(ts);
  ASSERT_TRUE(result.has_value());
  ensure_monotonicity(*result);
  ASSERT_FALSE(result->is_realtime());
  ASSERT_TRUE(AbsTimeout::from_monotonic(result->get_timespec()).has_value());
}
TEST(LlvmLibcSupportLinuxTimeoutTest, ConvertClockFailsOnInvalidClockId) {
  const clockid_t bad_clock = static_cast<clockid_t>(-1);
  LIBC_NAMESPACE::cpp::optional<timespec> bad_from =
      LIBC_NAMESPACE::internal::convert_clock(timespec{0, 0}, bad_clock,
                                              CLOCK_MONOTONIC);
  EXPECT_FALSE(bad_from.has_value());
  LIBC_NAMESPACE::cpp::optional<timespec> bad_to =
      LIBC_NAMESPACE::internal::convert_clock(timespec{0, 0}, CLOCK_REALTIME,
                                              bad_clock);
  EXPECT_FALSE(bad_to.has_value());
}
TEST(LlvmLibcSupportLinuxTimeoutTest, ToMonotonicTimeout) {
  auto mono = AbsTimeout::from_monotonic(timespec{1234, 567});
  ASSERT_TRUE(mono.has_value());
  MonotonicTimeout wrapped =
      LIBC_NAMESPACE::internal::to_monotonic_timeout(*mono);
  EXPECT_FALSE(wrapped.as_abs_timeout().is_realtime());
  EXPECT_EQ(wrapped.get_timespec().tv_sec, static_cast<time_t>(1234));
  EXPECT_EQ(wrapped.get_timespec().tv_nsec,
            static_cast<decltype(wrapped.get_timespec().tv_nsec)>(567));

  // A realtime epoch timestamp converts before monotonic epoch and clamps to 0.
  auto epoch_rt = AbsTimeout::from_realtime(timespec{0, 0});
  ASSERT_TRUE(epoch_rt.has_value());
  MonotonicTimeout clamped =
      LIBC_NAMESPACE::internal::to_monotonic_timeout(*epoch_rt);
  EXPECT_FALSE(clamped.as_abs_timeout().is_realtime());
  EXPECT_EQ(clamped.get_timespec().tv_sec, static_cast<time_t>(0));
  EXPECT_EQ(clamped.get_timespec().tv_nsec,
            static_cast<decltype(clamped.get_timespec().tv_nsec)>(0));
}
