//===-- Unittests for the float to string tables --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/__support/float_to_string.h"
#include "test/UnitTest/Test.h"

constexpr uint32_t TABLE_FRACTION_LEN = 112;

TEST(LlvmLibcFloatToStringTest, LongDoubleTableRowLengths) {
  constexpr size_t NUM_ROWS = sizeof(LIBC_NAMESPACE::POW10_OFFSET) /
                              sizeof(LIBC_NAMESPACE::POW10_OFFSET[0]);
  constexpr size_t TOTAL_ENTRIES = sizeof(LIBC_NAMESPACE::POW10_SPLIT) /
                                   sizeof(LIBC_NAMESPACE::POW10_SPLIT[0]);

  for (size_t idx = 0; idx < NUM_ROWS; ++idx) {
    const size_t row_end = (idx + 1 < NUM_ROWS)
                               ? LIBC_NAMESPACE::POW10_OFFSET[idx + 1]
                               : TOTAL_ENTRIES;
    const size_t row_len = row_end - LIBC_NAMESPACE::POW10_OFFSET[idx];
    const size_t blocks_requested = LIBC_NAMESPACE::internal::length_for_num(
        static_cast<uint32_t>(idx * LIBC_NAMESPACE::IDX_SIZE),
        TABLE_FRACTION_LEN);

    EXPECT_GE(row_len, blocks_requested);
  }
}
