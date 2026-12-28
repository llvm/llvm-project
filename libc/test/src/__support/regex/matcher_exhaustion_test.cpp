//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Pool- and heap-exhaustion tests for the regex matcher.
///
/// The first test fills an ExprPool up to MAX_NODE_LIMIT, taking a large share
/// of the fixed 1 MiB hermetic test heap (which is never freed), and the
/// remaining tests deliberately exhaust it.  That does not fit alongside
/// matcher_limits_test, so it lives in its own binary.
///
//===----------------------------------------------------------------------===//

#include "hdr/regex_macros.h"
#include "hdr/types/size_t.h"
#include "src/__support/error_or.h"
#include "src/__support/regex/regex_ast.h"
#include "src/__support/regex/regex_expr_pool.h"
#include "src/__support/regex/regex_matcher.h"
#include "test/UnitTest/Test.h"
#include "test/src/__support/regex/expr_builder.h"

using LIBC_NAMESPACE::ErrorOr;
using LIBC_NAMESPACE::regex::ANCHOR_BOL;
using LIBC_NAMESPACE::regex::derivative;
using LIBC_NAMESPACE::regex::EMPTY_SET_ID;
using LIBC_NAMESPACE::regex::EMPTY_STR_ID;
using LIBC_NAMESPACE::regex::ExprId;
using LIBC_NAMESPACE::regex::ExprPool;
using LIBC_NAMESPACE::regex::reverse_expr;
using LIBC_NAMESPACE::testing::ExprBuilder;

namespace {

// Fills the rest of b's pool with a chain of 'z' literals, so that the next
// node anything tries to intern fails.  The caller's expressions must not use
// 'z'.
void fill_pool(ExprBuilder &b) {
  const ExprId z = b.lit('z');
  ExprId filler = z;
  while (b.raw().size() < ExprPool::MAX_NODE_LIMIT) {
    ErrorOr<ExprId> next = b.raw().make_concat(z, filler);
    ASSERT_TRUE(next.has_value());
    filler = *next;
  }
}

} // namespace

TEST(LlvmLibcRegexMatcherExhaustionTest, ReverseExprReturnsEspaceOnFullPool) {
  ExprBuilder b;
  // "ab" is a child of the Alt, Star and Repeat cases.  Its reversal "ba" is
  // interned here, so that the first node each of them needs is its own
  // reversed root.
  const ExprId ab = b.cat(b.lit('a'), b.lit('b'));
  const ExprId ba = b.cat(b.lit('b'), b.lit('a'));
  // Reversing '^' needs a '$' node, which is not interned.
  const ExprId bol = ExprBuilder::unwrap(b.raw().make_anchor(ANCHOR_BOL));

  struct Case {
    const char *name;
    ExprId root;
  };
  const Case cases[] = {
      {"Concat", b.cat(b.lit('c'), b.lit('d'))},
      {"Alt", b.alt(ab, b.lit('c'))},
      {"Star", b.star(ab)},
      {"Repeat", b.rep(ab, 2, 4)},
      {"Anchor", bol},
      {"Anchor inside an Alt", b.alt(bol, b.lit('c'))},
  };
  fill_pool(b);
  ASSERT_EQ(b.raw().size(), ExprPool::MAX_NODE_LIMIT);

  for (const Case &c : cases) {
    ErrorOr<ExprId> rev = reverse_expr(c.root, b.raw());
    ASSERT_FALSE(rev.has_value()) << c.name << "\n";
    EXPECT_EQ(rev.error(), REG_ESPACE) << c.name << "\n";
  }

  // The full pool still works for a reversal that needs no new node.
  EXPECT_EQ(ExprBuilder::unwrap(reverse_expr(ab, b.raw())), ba);
}

// Full-build unit tests, the only kind there is for regex, link
// HermeticTestUtils's fixed 1 MiB bump buffer.  It never takes memory back, so
// repeating a call that allocates uses it up.  EXPECT_EXITS isolates the
// exhaustion of that buffer to a forked child process.  Every call in the loops
// below allocates, so the buffer runs out in fewer calls than it has bytes.
constexpr size_t MAX_CALLS = size_t(1) << 20;

// Exhausting the bump buffer cannot reliably fail a later allocation in a
// call whose first allocation must succeed, so reverse_expr()'s stack-growth
// failure (after its memo table allocates) is not tested directly here.  The
// derivative test below covers the shared FrameStack growth failure instead.
// TODO: test reverse_expr()'s stack-growth failure once HermeticTestUtils
// supports allocation fault injection.
TEST(LlvmLibcRegexMatcherExhaustionTest,
     ReverseExprReturnsEspaceWhenAllocationFails) {
  EXPECT_EXITS(
      [] {
        ExprBuilder b;
        // Seed 257 nodes first so each memo table is ~1 KiB and exhausts the
        // remaining ~700 KiB of the 1 MiB bump buffer in ~650 calls rather than
        // tens of thousands.
        const ExprId z = b.lit('z');
        ExprId pad = z;
        for (size_t i = 0; i < 256; ++i)
          pad = b.cat(z, pad);
        const ExprId ab = b.cat(b.lit('a'), b.lit('b'));
        // With the reversal interned, the memo table is the only thing a call
        // allocates.
        const ExprId ba = b.cat(b.lit('b'), b.lit('a'));
        for (size_t i = 0; i < MAX_CALLS; ++i) {
          ErrorOr<ExprId> rev = reverse_expr(ab, b.raw());
          if (!rev.has_value()) {
            if (rev.error() != REG_ESPACE)
              __builtin_trap();
            return;
          }
          if (*rev != ba)
            __builtin_trap();
        }
        // The buffer never ran out.
        __builtin_trap();
      },
      0);
}

TEST(LlvmLibcRegexMatcherExhaustionTest,
     DerivativeReturnsEspaceWhenAllocationFails) {
  EXPECT_EXITS(
      [] {
        ExprBuilder b;
        // 24 optional 'a's before a 'b' nest deeper than DerivStack's inline
        // frames.  The derivative by 'x' is EMPTY_SET_ID, which interns
        // nothing, so the stack is the only thing a call allocates.
        const ExprId opt_a = b.alt(EMPTY_STR_ID, b.lit('a'));
        ExprId chain = b.lit('b');
        for (size_t i = 0; i < 24; ++i)
          chain = b.cat(opt_a, chain);
        for (size_t i = 0; i < MAX_CALLS; ++i) {
          ErrorOr<ExprId> d = derivative(chain, 'x', b.raw());
          if (!d.has_value()) {
            if (d.error() != REG_ESPACE)
              __builtin_trap();
            return;
          }
          if (*d != EMPTY_SET_ID)
            __builtin_trap();
        }
        // The buffer never ran out.
        __builtin_trap();
      },
      0);
}
