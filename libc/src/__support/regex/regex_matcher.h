//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Brzozowski derivative evaluation and regular expression matching interface.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_REGEX_REGEX_MATCHER_H
#define LLVM_LIBC_SRC___SUPPORT_REGEX_REGEX_MATCHER_H

#include "hdr/types/size_t.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/regex/regex_ast.h"
#include "src/__support/regex/regex_expr_pool.h"
#include "src/__support/regex/regex_internal.h"

namespace LIBC_NAMESPACE_DECL {
namespace regex {

/// Outcome of evaluating a regular expression against an input string.
enum class MatchResult {
  Match,
  NoMatch,
  OutOfMemory,
};

/// Byte offset range [start, end) of a whole match within input.
struct MatchSpan {
  size_t start = 0;
  size_t end = 0;
};

/// Evaluates whether id can match the empty string at a fencepost with the
/// given active AnchorKind bitmask in O(1) via the precomputed 4-bit mask.
LIBC_INLINE bool nullable(ExprId id, uint8_t anchor_ctx, const ExprPool &pool) {
  return ((pool.get(id).nullable_mask >> (anchor_ctx & ALL_ANCHORS_MASK)) &
          1u) != 0;
}

/// Computes the Brzozowski derivative D_c(id) with respect to character c
/// when stepping across c from a fencepost with active anchor mask ctx_before.
///
/// Formally, D_c(L) = { w | c . w in L }.
ErrorOr<ExprId> derivative(ExprId id, char c, ExprPool &pool,
                           uint8_t ctx_before = 0);

/// Returns an expression that matches the reverse of every string that root
/// matches, with ANCHOR_BOL and ANCHOR_EOL swapped.  The new nodes are interned
/// in pool.  Returns REG_BADPAT if root is not a valid expression in pool, or
/// REG_ESPACE if pool or heap allocation fails; nodes interned before a failure
/// remain in pool and count against ExprPool::MAX_NODE_LIMIT.
ErrorOr<ExprId> reverse_expr(ExprId root, ExprPool &pool);

/// Evaluates whether pattern matches any substring of input using lazy
/// Brzozowski derivatives.
MatchResult match(ExprPool &pool, const ExprId pattern, cpp::string_view input,
                  int cflags = 0, int eflags = 0);

/// Evaluates a compiled RegexInternal against input.
LIBC_INLINE MatchResult match(RegexInternal &internal, cpp::string_view input,
                              int eflags = 0) {
  return match(internal.pool, internal.root, input, internal.cflags, eflags);
}

/// Finds the POSIX leftmost-longest whole-match byte span [start, end) of
/// pattern in input.  reversed_pattern must be reverse_expr(pattern, pool);
/// an invalid reversed_pattern asserts in debug builds and returns
/// OutOfMemory in release builds.  An invalid or EMPTY_SET_ID pattern returns
/// NoMatch.  cflags must match the flags used to parse pattern (REG_NEWLINE
/// affects anchor context).  Makes up to four linear scans of input and interns
/// the states they reach in pool, so it can return OutOfMemory where match()
/// returns Match.  Leaves span untouched unless MatchResult::Match is returned.
MatchResult match_span(ExprPool &pool, const ExprId pattern,
                       const ExprId reversed_pattern, cpp::string_view input,
                       MatchSpan &span, int cflags = 0, int eflags = 0);

/// Finds the POSIX leftmost-longest whole-match byte span for a compiled
/// RegexInternal (must have been compiled without REG_NOSUB).
LIBC_INLINE MatchResult match_span(RegexInternal &internal,
                                   cpp::string_view input, MatchSpan &span,
                                   int eflags = 0) {
  return match_span(internal.pool, internal.root, internal.reversed_root, input,
                    span, internal.cflags, eflags);
}

} // namespace regex
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_REGEX_REGEX_MATCHER_H
