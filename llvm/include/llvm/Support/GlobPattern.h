//===-- GlobPattern.h - glob pattern matcher implementation -*- C++ -*-----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a glob pattern matcher.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_SUPPORT_GLOBPATTERN_H
#define LLVM_SUPPORT_GLOBPATTERN_H

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Error.h"
#include <optional>
#include <string>

namespace llvm {

/// This class implements a glob pattern matcher similar to the one found in
/// bash, but with some key differences. Namely, that `*` matches all
/// characters and does not exclude path separators.
///
/// * `?` matches a single character.
/// * `*` matches zero or more characters.
/// * `[<chars>]` matches one character in the bracket. Character ranges,
///   e.g., `[a-z]`, and negative sets via `[^ab]` or `[!ab]` are also
///   supported.
/// * `{<glob>,...}` matches one of the globs in the list. Nested brace
///   expansions are not supported. If \p MaxSubPatterns is empty then
///   brace expansions are not supported and characters `{,}` are treated as
///   literals.
/// * `\` escapes the next character so it is treated as a literal.
///
/// Some known edge cases are:
/// * The literal `]` is allowed as the first character in a character class,
///    i.e., `[]]` is valid and matches the literal `]`.
/// * The empty character class, i.e., `[]`, is invalid.
/// * Empty or singleton brace expansions, e.g., `{}`, `{a}`, are invalid.
/// * The literals `}` and `,` that are not inside a brace expansion are taken
///   as literals, e.g., `,}` is valid but `{` is not.
///
/// Examples:
/// * `*[/\\]foo.{c,cpp}` will match (unix or windows) paths to files named
///   `foo.c` or `foo.cpp`.
/// * `_Z{N,NK,}S[tabsoid]*` will match mangled C++ standard library functions.
class GlobPattern {
public:
  /// \param Pat the pattern to match against
  /// \param MaxSubPatterns if provided limit the number of allowed subpatterns
  ///                       created from expanding braces otherwise disable
  ///                       brace expansion
  LLVM_ABI static Expected<GlobPattern>
  create(StringRef Pat, std::optional<size_t> MaxSubPatterns = {},
         bool SlashAgnostic = false);
  /// \returns \p true if \p S matches this glob pattern
  LLVM_ABI bool match(StringRef S) const;

  /// \returns the single string this pattern matches, if the pattern contains
  /// no unescaped metacharacters; otherwise std::nullopt. Escapes are resolved,
  /// so `a\*b` yields `a*b`. Characters that are only special in context (`]`,
  /// `}`, `,`) do not make a pattern non-literal.
  LLVM_ABI std::optional<std::string> asLiteral() const;

  /// \returns \p true if \p Pat contains no metacharacters at all, so that a
  /// pattern created from it matches exactly the string \p Pat. Unlike
  /// `asLiteral`, escapes are treated as metacharacters, which makes this a
  /// cheap test that needs no `GlobPattern` object. In slash-agnostic mode
  /// slashes count as metacharacters.
  LLVM_ABI static bool isPlainLiteral(StringRef Pat,
                                      bool SlashAgnostic = false);

  // Returns true for glob pattern "*". Can be used to avoid expensive
  // preparation/acquisition of the input for match().
  bool isTrivialMatchAll() const {
    if (PrefixSize)
      return false;
    if (SuffixSize)
      return false;
    if (SubGlobs.size() != 1)
      return false;
    return SubGlobs[0].getPat() == "*";
  }

  // The following functions are just shortcuts for faster matching. They are
  // conservative to simplify implementations.

  // Returns plain prefix of the pattern.
  StringRef prefix() const { return Pattern.take_front(PrefixSize); }
  // Returns plain suffix of the pattern.
  StringRef suffix() const { return Pattern.take_back(SuffixSize); }
  // Returns the longest plain substring of the pattern between prefix and
  // suffix.
  LLVM_ABI StringRef longest_substr() const;

private:
  StringRef Pattern;
  size_t PrefixSize = 0;
  size_t SuffixSize = 0;
  bool SlashAgnostic = false;

  struct SubGlobPattern {
    /// \param Pat the pattern to match against
    LLVM_ABI static Expected<SubGlobPattern> create(StringRef Pat,
                                                    bool SlashAgnostic);
    /// \returns \p true if \p S matches this glob pattern
    LLVM_ABI bool match(StringRef S, bool SlashAgnostic) const;
    StringRef getPat() const { return StringRef(Pat.data(), Pat.size()); }
    /// \returns \p true if this sub-pattern matches exactly one string.
    bool isLiteral() const { return Brackets.empty() && !HasWildcard; }

    // Brackets with their end position and matched bytes.
    struct Bracket {
      size_t NextOffset;
      BitVector Bytes;
    };
    SmallVector<Bracket, 0> Brackets;
    // Set while parsing if an unescaped '*' or '?' is present.
    bool HasWildcard = false;
    SmallVector<char, 0> Pat;
  };
  SmallVector<SubGlobPattern, 1> SubGlobs;
};
}

#endif // LLVM_SUPPORT_GLOBPATTERN_H
