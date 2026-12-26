//===- llvm-rts/ADT/StringRef.h - Non-owning string reference --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_RTS_ADT_STRINGREF_H
#define LLVM_RTS_ADT_STRINGREF_H

#include "llvm-rts/ADT/Ops.h"

namespace llvm_rts {

/// A non-owning reference to a string, similar to llvm::StringRef.
///
/// Ops provides the checks and the memory operations, see llvm-rts/ADT/Ops.h.
template <typename Ops> class StringRef final {
  const char *Data;
  size_t Len;

  static bool isSpace(char C) { return C == ' ' || (C >= '\t' && C <= '\r'); }
  static bool isDigit(char C) { return C >= '0' && C <= '9'; }

public:
  static constexpr size_t npos = ~size_t(0);

  StringRef(const char *Str) : Data(Str), Len(Str ? Ops::strLen(Str) : 0) {}
  StringRef(const char *Str, size_t Length) : Data(Str), Len(Length) {
    LLVM_RTS_CHECK(Ops, Data || !Len, "len must be 0 for nullptr data");
  }

  /// Check if the string starts with the given prefix and remove it from the
  /// string afterwards.
  bool consume_front(StringRef Prefix) {
    if (Len < Prefix.Len)
      return false;
    if (empty() || Prefix.empty()) // avoid calling memcmp on potential nullptr
      return true;
    if (Ops::memCmp(Data, Prefix.Data, Prefix.Len) != 0)
      return false;
    drop_front(Prefix.Len);
    return true;
  }

  /// Consume a decimal integer from the start of the string. On failure
  /// (no digits, a disallowed sign or zero, or overflow), the string is left
  /// unchanged.
  bool consume_integer(int &Value, bool AllowZero = true,
                       bool AllowNegative = false) {
    StringRef Orig = *this;
    bool IsNegative = consume_front("-");
    size_t NumDigits = count_while(isDigit);
    // Accumulate the negated value: the most negative int has no positive
    // counterpart.
    constexpr int MaxInt = static_cast<int>(~0u >> 1);
    const int Min = IsNegative ? -MaxInt - 1 : -MaxInt;
    int Result = 0;
    for (size_t I = 0; I < NumDigits; ++I) {
      int Digit = Data[I] - '0';
      if (Result < (Min + Digit) / 10) {
        NumDigits = 0;
        break;
      }
      Result = Result * 10 - Digit;
    }
    if ((IsNegative && !AllowNegative) || !NumDigits ||
        (!AllowZero && Result == 0)) {
      *this = Orig;
      return false;
    }
    drop_front(NumDigits);
    Value = IsNegative ? Result : -Result;
    return true;
  }

  /// Count the number of characters in the string while the predicate returns
  /// true.
  template <typename Fn> size_t count_while(const Fn &Predicate) const {
    size_t N = find_if_not(Predicate);
    return N == npos ? Len : N;
  }

  /// Drop the first N characters from the string.
  /// (Limit N to the length of the string.)
  void drop_front(size_t N) {
    if (N > Len)
      N = Len;
    Data += N;
    Len -= N;
  }

  /// Drop characters from the string while the predicate returns true.
  template <typename Fn> void drop_while(const Fn &Predicate) {
    drop_front(count_while(Predicate));
  }

  bool empty() const { return Len == 0; }

  /// Return the index of the first character in the string for which the
  /// predicate returns true.
  /// Returns npos if no match is found.
  template <typename Fn> size_t find_if(const Fn &Predicate) const {
    size_t I = 0;
    while (I < Len && !Predicate(Data[I]))
      ++I;
    return I < Len ? I : npos;
  }

  /// Return the index of the first character in the string for which the
  /// predicate returns false.
  /// Returns npos if no match is found.
  template <typename Fn> size_t find_if_not(const Fn &Predicate) const {
    return find_if([&Predicate](char C) { return !Predicate(C); });
  }

  const char *data() const { return Data; }
  size_t length() const { return Len; }
  size_t size() const { return Len; }

  /// Drop ASCII whitespace from the start of the string.
  void skip_space() { drop_while(isSpace); }

  /// Construct a new string with the longest prefix of the original string that
  /// satisfies the predicate. Doesn't modify the original string.
  template <typename Fn> StringRef take_while(const Fn &Predicate) const {
    return StringRef(Data, count_while(Predicate));
  }

  const char *begin() const { return Data; }
  const char *end() const { return Data + Len; }
};

} // namespace llvm_rts

#endif // LLVM_RTS_ADT_STRINGREF_H
