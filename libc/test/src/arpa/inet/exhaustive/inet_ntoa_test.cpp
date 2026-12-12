//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Exhaustive test for inet_ntoa over all 2^32 IPv4 addresses.
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "hdr/types/struct_in_addr.h"
#include "src/__support/ctype_utils.h"
#include "src/__support/net/byte_order.h"
#include "src/arpa/inet/inet_ntoa.h"
#include "test/UnitTest/Test.h"

#include <atomic>
#include <cstddef>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

static constexpr uint64_t NUM_ADDRESSES = 1ULL << 32;
// Number of consecutive addresses a thread claims at a time.
static constexpr uint64_t CHUNK_SIZE = 1ULL << 20;
// Progress is reported each time this many addresses have been claimed.
static constexpr uint64_t PROGRESS_INTERVAL = NUM_ADDRESSES / 64;
// Longest result is "255.255.255.255" plus the terminating null byte.
static constexpr size_t MAX_RESULT_SIZE = 16;

// `value` holds the octets from most to least significant, so that consecutive
// values share their leading octets.
static struct in_addr make_addr(uint32_t value) {
  struct in_addr addr;
  addr.s_addr = LIBC_NAMESPACE::net::hton(value);
  return addr;
}

// Reference formatting which shares only the digit to character conversion
// with the implementation. `dst` must have room for MAX_RESULT_SIZE bytes.
static void format_expected(uint32_t value, char *dst) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    int octet = static_cast<int>((value >> shift) & 0xff);
    if (octet >= 100)
      *dst++ = LIBC_NAMESPACE::internal::int_to_b36_char(octet / 100);
    if (octet >= 10)
      *dst++ = LIBC_NAMESPACE::internal::int_to_b36_char(octet / 10 % 10);
    *dst++ = LIBC_NAMESPACE::internal::int_to_b36_char(octet % 10);
    *dst++ = shift == 0 ? '\0' : '.';
  }
}

// Never reads `actual` past the first byte that differs from `expected`, so a
// result with a missing null terminator is reported instead of overread.
static bool matches_expected(const char *expected, const char *actual) {
  for (size_t i = 0; i < MAX_RESULT_SIZE; ++i) {
    if (actual[i] != expected[i])
      return false;
    if (expected[i] == '\0')
      return true;
  }
  return false;
}

static bool check(uint32_t value) {
  char expected[MAX_RESULT_SIZE];
  format_expected(value, expected);
  const char *actual = LIBC_NAMESPACE::inet_ntoa(make_addr(value));
  return actual != nullptr && matches_expected(expected, actual);
}

static void record_first_failure(std::atomic<uint64_t> &first_failure,
                                 uint64_t value) {
  uint64_t current = first_failure.load();
  while (value < current &&
         !first_failure.compare_exchange_weak(current, value))
    ;
}

TEST(LlvmLibcInetNtoaExhaustiveTest, AllAddresses) {
  unsigned n_threads = std::thread::hardware_concurrency();
#ifdef LIBC_TEST_MAX_CONCURRENCY
  if (n_threads == 0 || n_threads > LIBC_TEST_MAX_CONCURRENCY)
    n_threads = LIBC_TEST_MAX_CONCURRENCY;
#endif
  if (n_threads == 0)
    n_threads = 1;

  std::atomic<uint64_t> next_chunk(0);
  std::atomic<uint64_t> failed(0);
  // NUM_ADDRESSES means that no address has failed.
  std::atomic<uint64_t> first_failure(NUM_ADDRESSES);

  std::vector<std::thread> thread_list;
  thread_list.reserve(n_threads);
  for (unsigned i = 0; i < n_threads; ++i) {
    thread_list.emplace_back([&]() {
      while (true) {
        uint64_t begin = next_chunk.fetch_add(CHUNK_SIZE);
        if (begin >= NUM_ADDRESSES)
          return;
        if (begin % PROGRESS_INTERVAL == 0) {
          std::stringstream msg;
          msg << (100 * begin / NUM_ADDRESSES) << "% is in process     \r";
          std::cout << msg.str() << std::flush;
        }

        uint64_t failed_in_chunk = 0;
        for (uint64_t value = begin; value < begin + CHUNK_SIZE; ++value) {
          if (check(static_cast<uint32_t>(value)))
            continue;
          if (failed_in_chunk == 0)
            record_first_failure(first_failure, value);
          ++failed_in_chunk;
        }
        if (failed_in_chunk > 0)
          failed.fetch_add(failed_in_chunk);
      }
    });
  }
  for (std::thread &thread : thread_list)
    thread.join();
  std::cout << std::endl;

  // Repeat the lowest failing address on this thread to report its strings.
  if (first_failure.load() < NUM_ADDRESSES) {
    uint32_t value = static_cast<uint32_t>(first_failure.load());
    char expected[MAX_RESULT_SIZE];
    format_expected(value, expected);
    EXPECT_STREQ(expected, LIBC_NAMESPACE::inet_ntoa(make_addr(value)));
  }
  ASSERT_EQ(failed.load(), uint64_t{0});
}
