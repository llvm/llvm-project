//===--- FormatTokenLexerSafeCxx.cpp - Safe C++ tokens --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the parts of FormatTokenLexer that recognize the syntax
// of Safe C++.
//
//===----------------------------------------------------------------------===//

#include "FormatToken.h"
#include "FormatTokenLexer.h"

namespace clang {
namespace format {

// Follows `#feature on safety` and `#feature off safety` lines, which turn
// Safe C++ on and off for the rest of the file.
void FormatTokenLexer::updateSafeCxxState() {
  if (Tokens.size() < 4)
    return;
  const auto *Last = Tokens.end() - 4;
  if (Last[0]->isNot(tok::hash) ||
      (Last[0]->NewlinesBefore == 0 && !Last[0]->IsFirst) ||
      !Last[1]->is(Keywords.kw_feature) || !Last[3]->is(Keywords.kw_safety)) {
    return;
  }
  if (Last[2]->TokenText == "on")
    SafeCxxOn = true;
  else if (Last[2]->TokenText == "off")
    SafeCxxOn = false;
}

// Merges the tokens from Tokens[First] to the last into Tokens[First], which
// keeps the text between them as it is. Fails if a line break is among them.
// With AsIdentifier, the merged token is an identifier spelled as the text.
bool FormatTokenLexer::mergeSafeCxxRange(size_t First, bool AsIdentifier) {
  for (size_t I = First + 1; I < Tokens.size(); ++I)
    if (Tokens[I]->NewlinesBefore > 0)
      return false;
  FormatToken &Tok = *Tokens[First];
  const FormatToken &Last = *Tokens.back();
  const char *Begin = Tok.TokenText.data();
  const char *End = Last.TokenText.data() + Last.TokenText.size();
  Tok.TokenText = StringRef(Begin, End - Begin);
  Tok.ColumnWidth = encoding::columnWidthWithTabs(
      Tok.TokenText, Tok.OriginalColumn, Style.TabWidth, Encoding);
  if (AsIdentifier) {
    Tok.Tok.setKind(tok::identifier);
    Tok.Tok.setIdentifierInfo(&IdentTable.get(Tok.TokenText));
  }
  Tokens.resize(First + 1);
  return true;
}

// Safe C++ code (see FormatToken::SafeCxx):
// - A borrow `^` is formatted as `&` is: a declarator (`T^ x`), an operator
//   on an operand (`^x`, `^const x`) or, between operands, exclusive-or.
//   `^^` is formatted as `&&`. The text stays as written.
// - A lifetime written right after a name or a borrow, `/a` or `/(a, b)`,
//   with no space around the `/`, becomes part of the token before it:
//   `str/a`, `^/a`, `holder/(a)`. After `>` or `)` it is a token of its
//   own, which nothing is put before: `Box<int>/a`, `(*)/(a)`. Division
//   written without spaces in such code is left as it is.
// - An array or slice type, `[T; N]` or `[T; dyn]`, is one identifier.
// - The arrow of a match arm, `=>`, is one token, and so is a type trait
//   in Circle's form, `T~is_trivially_copyable`.
// - A string or character literal followed with no space by a name is one
//   token: the name is a literal suffix (`"abc"s2`).
bool FormatTokenLexer::tryMergeSafeCxxTokens() {
  FormatToken &Last = *Tokens.back();
  if (Last.is(tok::caret) && Last.TokenText == "^") {
    Last.Tok.setKind(tok::amp);
  } else if (Last.is(tok::caretcaret)) {
    Last.Tok.setKind(tok::ampamp);
    return false;
  }
  if (Tokens.size() < 2)
    return false;
  FormatToken &Prev = *Tokens.end()[-2];

  if (Last.is(tok::amp) && Last.TokenText == "^" && Prev.is(tok::amp) &&
      Prev.TokenText == "^" && !Last.hasWhitespaceBefore()) {
    Prev.Tok.setKind(tok::ampamp);
    return mergeSafeCxxRange(Tokens.size() - 2, /*AsIdentifier=*/false);
  }

  if (Last.is(tok::greater) && Prev.is(tok::equal) && Prev.TokenText == "=" &&
      !Last.hasWhitespaceBefore()) {
    return mergeSafeCxxRange(Tokens.size() - 2, /*AsIdentifier=*/false);
  }

  if (Last.isOneOf(tok::identifier, tok::kw_static) &&
      !Last.hasWhitespaceBefore() && Prev.is(tok::slash) &&
      !Prev.hasWhitespaceBefore() && Tokens.size() >= 3) {
    FormatToken &Owner = *Tokens.end()[-3];
    if (Owner.is(tok::identifier) || Owner.isTypeName(LangOpts) ||
        (Owner.isOneOf(tok::amp, tok::ampamp) &&
         Owner.TokenText.starts_with("^"))) {
      return mergeSafeCxxRange(Tokens.size() - 3, /*AsIdentifier=*/false);
    }
    if (Owner.isOneOf(tok::greater, tok::r_paren))
      return mergeSafeCxxRange(Tokens.size() - 2, /*AsIdentifier=*/true);
  }

  // A type trait in Circle's form, `T~is_trivially_copyable`.
  if (Last.is(tok::identifier) && !Last.hasWhitespaceBefore() &&
      Prev.is(tok::tilde) && !Prev.hasWhitespaceBefore() &&
      Tokens.size() >= 3 &&
      (Tokens.end()[-3]->is(tok::identifier) ||
       Tokens.end()[-3]->isTypeName(LangOpts))) {
    return mergeSafeCxxRange(Tokens.size() - 3, /*AsIdentifier=*/false);
  }

  if (Last.is(tok::identifier) && !Last.hasWhitespaceBefore() &&
      (Prev.isOneOf(tok::char_constant, tok::wide_char_constant,
                    tok::utf8_char_constant, tok::utf16_char_constant,
                    tok::utf32_char_constant) ||
       tok::isStringLiteral(Prev.Tok.getKind()))) {
    return mergeSafeCxxRange(Tokens.size() - 2, /*AsIdentifier=*/false);
  }

  // The closing bracket of `/( ... )` or of `[T; N]`: find the opening one.
  if (!Last.isOneOf(tok::r_paren, tok::r_square))
    return false;
  const tok::TokenKind Open =
      Last.is(tok::r_paren) ? tok::l_paren : tok::l_square;
  int Depth = 0;
  bool TopLevelSemi = false;
  size_t I = Tokens.size();
  while (I-- > 0) {
    const FormatToken &Tok = *Tokens[I];
    if (Tok.isOneOf(tok::l_brace, tok::r_brace))
      return false;
    if (Tok.isOneOf(tok::r_paren, tok::r_square)) {
      ++Depth;
    } else if (Tok.isOneOf(tok::l_paren, tok::l_square)) {
      if (--Depth == 0)
        break;
    } else if (Tok.is(tok::semi) && Depth == 1) {
      TopLevelSemi = true;
    }
  }
  if (I == size_t(-1) || I == 0 || Tokens[I]->isNot(Open))
    return false;
  if (Open == tok::l_square) {
    // `[[` begins an attribute.
    if (!TopLevelSemi || Tokens[I + 1]->is(tok::l_square))
      return false;
    return mergeSafeCxxRange(I, /*AsIdentifier=*/true);
  }
  const FormatToken &Slash = *Tokens[I - 1];
  if (Tokens[I]->hasWhitespaceBefore() || Slash.isNot(tok::slash) ||
      Slash.hasWhitespaceBefore() || I < 2) {
    return false;
  }
  const FormatToken &Owner = *Tokens[I - 2];
  if (Owner.is(tok::identifier) || Owner.isTypeName(LangOpts))
    return mergeSafeCxxRange(I - 2, /*AsIdentifier=*/false);
  if (Owner.isOneOf(tok::greater, tok::r_paren))
    return mergeSafeCxxRange(I - 1, /*AsIdentifier=*/true);
  return false;
}

} // namespace format
} // namespace clang
