//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Helper for exhaustive tests which check all 2^32 values of a 32 bit input.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TEST_SRC_ARPA_INET_EXHAUSTIVE_EXHAUSTIVE_TEST_H
#define LLVM_LIBC_TEST_SRC_ARPA_INET_EXHAUSTIVE_EXHAUSTIVE_TEST_H

#include "hdr/stdint_proxy.h"

#include <atomic>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

struct ExhaustiveResult {
  // Number of values for which the check failed.
  uint64_t failed;
  // Lowest value for which the check failed. Only valid if `failed` is not 0.
  uint32_t first_failure;
};

// Calls `check` with every uint32_t value and expects it to return whether the
// value passed. The calls are made concurrently from multiple threads.
template <typename CheckFn> ExhaustiveResult check_all_uint32(CheckFn check) {
  constexpr uint64_t NUM_VALUES = 1ULL << 32;
  // Number of consecutive values a thread claims at a time.
  constexpr uint64_t CHUNK_SIZE = 1ULL << 20;
  // Progress is reported each time this many values have been claimed.
  constexpr uint64_t PROGRESS_INTERVAL = NUM_VALUES / 64;

  unsigned n_threads = std::thread::hardware_concurrency();
#ifdef LIBC_TEST_MAX_CONCURRENCY
  if (n_threads == 0 || n_threads > LIBC_TEST_MAX_CONCURRENCY)
    n_threads = LIBC_TEST_MAX_CONCURRENCY;
#endif
  if (n_threads == 0)
    n_threads = 1;

  std::atomic<uint64_t> next_chunk(0);
  std::atomic<uint64_t> failed(0);
  // NUM_VALUES means that no value has failed.
  std::atomic<uint64_t> first_failure(NUM_VALUES);

  std::vector<std::thread> thread_list;
  thread_list.reserve(n_threads);
  for (unsigned i = 0; i < n_threads; ++i) {
    thread_list.emplace_back([&]() {
      while (true) {
        uint64_t begin = next_chunk.fetch_add(CHUNK_SIZE);
        if (begin >= NUM_VALUES)
          return;
        if (begin % PROGRESS_INTERVAL == 0) {
          std::stringstream msg;
          msg << (100 * begin / NUM_VALUES) << "% is in process     \r";
          std::cout << msg.str() << std::flush;
        }

        uint64_t failed_in_chunk = 0;
        for (uint64_t value = begin; value < begin + CHUNK_SIZE; ++value) {
          if (check(static_cast<uint32_t>(value)))
            continue;
          if (failed_in_chunk == 0) {
            uint64_t current = first_failure.load();
            while (value < current &&
                   !first_failure.compare_exchange_weak(current, value))
              ;
          }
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

  return {failed.load(), static_cast<uint32_t>(first_failure.load())};
}

#endif // LLVM_LIBC_TEST_SRC_ARPA_INET_EXHAUSTIVE_EXHAUSTIVE_TEST_H
