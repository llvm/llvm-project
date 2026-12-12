//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Pool-limit tests for patterns compiled to report match offsets.
///
/// Like regex_limits_test, these tests fill ExprPool up to MAX_NODE_LIMIT.
/// They live in their own test binary because the hermetic test heap is a
/// fixed 1 MiB that is never freed, and regex_limits_test already uses most of
/// it.
///
//===----------------------------------------------------------------------===//

#include "hdr/regex_macros.h"
#include "hdr/types/regex_t.h"
#include "hdr/types/size_t.h"
#include "src/__support/macros/attributes.h"
#include "src/regex/regcomp.h"
#include "src/regex/regfree.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcRegexSubmatchLimitsTest, ReversedPatternSharesNodeLimit) {
  // Known limit, see the TODO in regcomp(): the reversed copy of the pattern
  // shares the 10,000-node pool with the pattern itself.  6,000 literals fit on
  // their own, so the pattern compiles with REG_NOSUB, but not together with
  // their reversal.  The letters cycle because a run of one letter reads the
  // same in both directions, so its reversal would need no new nodes.
  static constexpr char CYCLE[] = "abcdefghij";
  // 'static' to avoid exhausting the stack on GPU targets.
  LIBC_CONSTINIT static char pattern[6001]{};
  for (size_t i = 0; i < 6000; ++i)
    pattern[i] = CYCLE[i % (sizeof(CYCLE) - 1)];

  regex_t preg{};
  ASSERT_EQ(LIBC_NAMESPACE::regcomp(&preg, pattern, REG_EXTENDED | REG_NOSUB),
            0);
  LIBC_NAMESPACE::regfree(&preg);

  // Calling regfree after the failed regcomp must be a safe no-op.
  EXPECT_EQ(LIBC_NAMESPACE::regcomp(&preg, pattern, REG_EXTENDED), REG_ESPACE);
  LIBC_NAMESPACE::regfree(&preg);
}
