//===- StringRefTest.cpp - Tests for rts::StringRef ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm-rts/ADT/StringRef.h"
#include "TestUtils.h"
#include "gtest/gtest.h"
#include <cctype>
#include <climits>
#include <cstring>
#include <string>

namespace {

using StringRef = llvm_rts::StringRef<TestOps>;

// Helper to compare StringRef content with a C string
static bool equals(const StringRef &s, const char *expected) {
  size_t expected_len = strlen(expected);
  if (s.length() != expected_len)
    return false;
  return memcmp(s.begin(), expected, expected_len) == 0;
}

//===----------------------------------------------------------------------===//
// Construction and Basic Properties
//===----------------------------------------------------------------------===//

TEST(StringRefTest, ConstructFromCString) {
  StringRef s("Hello");
  EXPECT_EQ(s.length(), 5u);
  EXPECT_TRUE(equals(s, "Hello"));
}

TEST(StringRefTest, ConstructFromCStringWithLength) {
  StringRef s("Hello World", 5);
  EXPECT_EQ(s.length(), 5u);
  EXPECT_TRUE(equals(s, "Hello"));
}

TEST(StringRefTest, ConstructEmpty) {
  StringRef s("");
  EXPECT_EQ(s.length(), 0u);
  EXPECT_TRUE(s.empty());
}

TEST(StringRefTest, ConstructFromNullptr) {
  const char *null_str = nullptr;
  StringRef s(null_str);
  EXPECT_EQ(s.length(), 0u);
  EXPECT_TRUE(s.empty());
}

TEST(StringRefTest, ConstructFromNullptrWithLength) {
  StringRef s(nullptr, 0);
  EXPECT_EQ(s.length(), 0u);
  EXPECT_TRUE(s.empty());
}

TEST(StringRefTest, NullptrOperations) {
  const char *null_str = nullptr;
  StringRef s(null_str);

  // Iterators on a null-backed string must be consistent and yield no
  // elements.
  EXPECT_EQ(s.begin(), s.end());
  EXPECT_EQ(s.end() - s.begin(), 0);

  std::string result;
  for (char c : s)
    result += c;
  EXPECT_TRUE(result.empty());

  // Consuming the empty prefix must succeed and leave the string empty.
  EXPECT_TRUE(s.consume_front(""));
  EXPECT_TRUE(s.empty());

  // Consuming a non-empty prefix must fail without dereferencing data.
  EXPECT_FALSE(s.consume_front("x"));

  // count_while must not dereference data when the string is empty.
  EXPECT_EQ(s.count_while([](char) { return true; }), 0u);
}

TEST(StringRefTest, Length) {
  EXPECT_EQ(StringRef("").length(), 0u);
  EXPECT_EQ(StringRef("a").length(), 1u);
  EXPECT_EQ(StringRef("hello").length(), 5u);
  EXPECT_EQ(StringRef("hello world").length(), 11u);
}

TEST(StringRefTest, Size) {
  EXPECT_EQ(StringRef("").size(), 0u);
  EXPECT_EQ(StringRef("a").size(), 1u);
  EXPECT_EQ(StringRef("hello").size(), 5u);
  EXPECT_EQ(StringRef("hello world").size(), 11u);
}

//===----------------------------------------------------------------------===//
// empty
//===----------------------------------------------------------------------===//

TEST(StringRefTest, EmptyString) {
  StringRef s("");
  EXPECT_TRUE(s.empty());
}

TEST(StringRefTest, NonEmptyString) {
  StringRef s("hello");
  EXPECT_FALSE(s.empty());
}

TEST(StringRefTest, EmptyAfterConsumeFront) {
  StringRef s("hello");
  EXPECT_FALSE(s.empty());

  s.consume_front("hello");

  EXPECT_TRUE(s.empty());
  EXPECT_EQ(s.length(), 0u);
}

TEST(StringRefTest, EmptyAfterDropFront) {
  StringRef s("abc");
  EXPECT_FALSE(s.empty());

  s.drop_front(3);

  EXPECT_TRUE(s.empty());
  EXPECT_EQ(s.length(), 0u);
}

TEST(StringRefTest, EmptyAfterDropWhile) {
  StringRef s("12345");
  EXPECT_FALSE(s.empty());

  s.drop_while([](char c) {
    return static_cast<bool>(isdigit(static_cast<unsigned char>(c)));
  });

  EXPECT_TRUE(s.empty());
  EXPECT_EQ(s.length(), 0u);
}

TEST(StringRefTest, EmptyAfterConsumeInteger) {
  StringRef s("42");
  int value = 0;
  EXPECT_FALSE(s.empty());

  s.consume_integer(value);

  EXPECT_TRUE(s.empty());
  EXPECT_EQ(s.length(), 0u);
  EXPECT_EQ(value, 42);
}

TEST(StringRefTest, NotEmptyAfterPartialConsume) {
  StringRef s("123abc");
  int value = 0;

  s.consume_integer(value);

  EXPECT_FALSE(s.empty());
  EXPECT_EQ(s.length(), 3u);
  EXPECT_TRUE(equals(s, "abc"));
}

//===----------------------------------------------------------------------===//
// Iterators
//===----------------------------------------------------------------------===//

TEST(StringRefTest, BeginEnd) {
  StringRef s("Hello");
  EXPECT_EQ(s.end() - s.begin(), 5);
  EXPECT_EQ(*s.begin(), 'H');
}

TEST(StringRefTest, RangeBasedFor) {
  StringRef s("abc");
  std::string result;
  for (char c : s) {
    result += c;
  }
  EXPECT_EQ(result, "abc");
}

//===----------------------------------------------------------------------===//
// Assignment
//===----------------------------------------------------------------------===//

TEST(StringRefTest, Assignment) {
  StringRef s1("First");
  StringRef s2("Second");

  s1 = s2;

  EXPECT_TRUE(equals(s1, "Second"));
  EXPECT_EQ(s1.length(), 6u);
}

TEST(StringRefTest, SelfAssignment) {
  StringRef s("Test");
  StringRef &s_ref = s;
  s = s_ref; // Avoid self-assignment warning
  EXPECT_TRUE(equals(s, "Test"));
  EXPECT_EQ(s.length(), 4u);
}

//===----------------------------------------------------------------------===//
// consume_front
//===----------------------------------------------------------------------===//

TEST(StringRefTest, ConsumeFrontSuccess) {
  StringRef s("Hello World");

  EXPECT_TRUE(s.consume_front("Hello"));
  EXPECT_EQ(s.length(), 6u);
  EXPECT_TRUE(equals(s, " World"));
}

TEST(StringRefTest, ConsumeFrontFailure) {
  StringRef s("Hello World");

  EXPECT_FALSE(s.consume_front("World"));
  EXPECT_EQ(s.length(), 11u);
  EXPECT_TRUE(equals(s, "Hello World"));
}

TEST(StringRefTest, ConsumeFrontEmpty) {
  StringRef s("Hello");

  EXPECT_TRUE(s.consume_front(""));
  EXPECT_EQ(s.length(), 5u);
}

TEST(StringRefTest, ConsumeFrontTooLong) {
  StringRef s("Hi");

  EXPECT_FALSE(s.consume_front("Hello"));
  EXPECT_EQ(s.length(), 2u);
}

TEST(StringRefTest, ConsumeFrontExact) {
  StringRef s("Hello");

  EXPECT_TRUE(s.consume_front("Hello"));
  EXPECT_EQ(s.length(), 0u);
}

TEST(StringRefTest, ConsumeFrontMultiple) {
  StringRef s("prefix:middle:suffix");

  EXPECT_TRUE(s.consume_front("prefix"));
  EXPECT_TRUE(s.consume_front(":"));
  EXPECT_TRUE(s.consume_front("middle"));
  EXPECT_TRUE(s.consume_front(":"));
  EXPECT_TRUE(equals(s, "suffix"));
}

//===----------------------------------------------------------------------===//
// consume_integer
//===----------------------------------------------------------------------===//

TEST(StringRefTest, ConsumeIntegerSimple) {
  StringRef s("42");
  int value = 0;

  EXPECT_TRUE(s.consume_integer(value));
  EXPECT_EQ(value, 42);
  EXPECT_EQ(s.length(), 0u);
}

TEST(StringRefTest, ConsumeIntegerWithTrailing) {
  StringRef s("123abc");
  int value = 0;

  EXPECT_TRUE(s.consume_integer(value));
  EXPECT_EQ(value, 123);
  EXPECT_TRUE(equals(s, "abc"));
}

TEST(StringRefTest, ConsumeIntegerZero) {
  StringRef s("0");
  int value = -1;

  // allow_zero = true by default
  EXPECT_TRUE(s.consume_integer(value));
  EXPECT_EQ(value, 0);
  EXPECT_EQ(s.length(), 0u);
}

TEST(StringRefTest, ConsumeIntegerZeroNotAllowed) {
  StringRef s("0rest");
  int value = -1;

  EXPECT_FALSE(s.consume_integer(value, /*allow_zero=*/false));
  // State should be restored on failure
  EXPECT_TRUE(equals(s, "0rest"));
}

TEST(StringRefTest, ConsumeIntegerNoDigits) {
  StringRef s("abc");
  int value = -1;

  // No digits to consume, should fail
  EXPECT_FALSE(s.consume_integer(value));
  // String should be unchanged
  EXPECT_TRUE(equals(s, "abc"));
}

TEST(StringRefTest, ConsumeIntegerEmpty) {
  StringRef s("");
  int value = -1;

  // Empty string has no digits, should fail
  EXPECT_FALSE(s.consume_integer(value));
}

TEST(StringRefTest, ConsumeIntegerLeadingZero) {
  StringRef s("007");
  int value = -1;

  EXPECT_TRUE(s.consume_integer(value));
  EXPECT_EQ(value, 7);
  EXPECT_EQ(s.length(), 0u);
}

TEST(StringRefTest, ConsumeIntegerNegativeAllowed) {
  StringRef s("-42rest");
  int value = 0;

  EXPECT_TRUE(s.consume_integer(value, true, true));
  EXPECT_EQ(value, -42);
  EXPECT_TRUE(equals(s, "rest"));
}

TEST(StringRefTest, ConsumeIntegerNegativeNotAllowed) {
  StringRef s("-42");
  int value = 0;

  EXPECT_FALSE(s.consume_integer(value, true, false));
  // State should be restored on failure
  EXPECT_TRUE(equals(s, "-42"));
}

TEST(StringRefTest, ConsumeIntegerMultipleDigits) {
  StringRef s("1234567890");
  int value = 0;

  EXPECT_TRUE(s.consume_integer(value));
  EXPECT_EQ(value, 1234567890);
}

TEST(StringRefTest, ConsumeIntegerMax) {
  std::string str = std::to_string(INT_MAX) + "rest";
  StringRef s(str.c_str());
  int value = 0;

  EXPECT_TRUE(s.consume_integer(value));
  EXPECT_EQ(value, INT_MAX);
  EXPECT_TRUE(equals(s, "rest"));
}

TEST(StringRefTest, ConsumeIntegerNegativeMax) {
  std::string str = std::to_string(-INT_MAX) + "rest";
  StringRef s(str.c_str());
  int value = 0;

  EXPECT_TRUE(s.consume_integer(value, true, true));
  EXPECT_EQ(value, -INT_MAX);
  EXPECT_TRUE(equals(s, "rest"));
}

TEST(StringRefTest, ConsumeIntegerMin) {
  std::string str = std::to_string(INT_MIN) + "rest";
  StringRef s(str.c_str());
  int value = 0;

  EXPECT_TRUE(s.consume_integer(value, true, true));
  EXPECT_EQ(value, INT_MIN);
  EXPECT_TRUE(equals(s, "rest"));
}

TEST(StringRefTest, ConsumeIntegerUnderflowByOne) {
  std::string str = std::to_string(static_cast<long long>(INT_MIN) - 1);
  StringRef s(str.c_str());
  int value = 0;

  EXPECT_FALSE(s.consume_integer(value, true, true));
  // State should be restored on failure
  EXPECT_TRUE(equals(s, str.c_str()));
}

TEST(StringRefTest, ConsumeIntegerOverflowByOne) {
  std::string str = std::to_string(static_cast<long long>(INT_MAX) + 1);
  StringRef s(str.c_str());
  int value = 0;

  EXPECT_FALSE(s.consume_integer(value));
  // State should be restored on failure
  EXPECT_TRUE(equals(s, str.c_str()));
}

TEST(StringRefTest, ConsumeIntegerOverflowManyDigits) {
  StringRef s("99999999999999999999999999999999rest");
  int value = 0;

  EXPECT_FALSE(s.consume_integer(value));
  // State should be restored on failure
  EXPECT_TRUE(equals(s, "99999999999999999999999999999999rest"));
}

TEST(StringRefTest, ConsumeIntegerNegativeOverflow) {
  StringRef s("-99999999999999999999999999999999rest");
  int value = 0;

  EXPECT_FALSE(s.consume_integer(value, true, true));
  // State should be restored on failure, including the sign
  EXPECT_TRUE(equals(s, "-99999999999999999999999999999999rest"));
}

//===----------------------------------------------------------------------===//
// drop_front
//===----------------------------------------------------------------------===//

TEST(StringRefTest, DropFront) {
  StringRef s("Hello World");

  s.drop_front(6);

  EXPECT_EQ(s.length(), 5u);
  EXPECT_TRUE(equals(s, "World"));
}

TEST(StringRefTest, DropFrontZero) {
  StringRef s("Hello");

  s.drop_front(0);

  EXPECT_EQ(s.length(), 5u);
  EXPECT_TRUE(equals(s, "Hello"));
}

TEST(StringRefTest, DropFrontAll) {
  StringRef s("Hello");

  s.drop_front(5);

  EXPECT_EQ(s.length(), 0u);
}

TEST(StringRefTest, DropFrontMoreThanLength) {
  StringRef s("Hi");

  s.drop_front(100);

  EXPECT_EQ(s.length(), 0u);
}

//===----------------------------------------------------------------------===//
// drop_while
//===----------------------------------------------------------------------===//

TEST(StringRefTest, DropWhileDigits) {
  StringRef s("123abc");

  s.drop_while([](char c) {
    return static_cast<bool>(isdigit(static_cast<unsigned char>(c)));
  });

  EXPECT_TRUE(equals(s, "abc"));
}

TEST(StringRefTest, DropWhileSpaces) {
  StringRef s("   hello");

  s.drop_while([](char c) { return c == ' '; });

  EXPECT_TRUE(equals(s, "hello"));
}

TEST(StringRefTest, DropWhileNone) {
  StringRef s("hello");

  s.drop_while([](char c) { return c == ' '; });

  EXPECT_TRUE(equals(s, "hello"));
}

TEST(StringRefTest, DropWhileAll) {
  StringRef s("12345");

  s.drop_while([](char c) {
    return static_cast<bool>(isdigit(static_cast<unsigned char>(c)));
  });

  EXPECT_EQ(s.length(), 0u);
}

//===----------------------------------------------------------------------===//
// count_while
//===----------------------------------------------------------------------===//

TEST(StringRefTest, CountWhileDigits) {
  StringRef s("123abc");

  size_t n = s.count_while(
      [](char c) { return isdigit(static_cast<unsigned char>(c)) != 0; });

  EXPECT_EQ(n, 3u);
}

TEST(StringRefTest, CountWhileAll) {
  StringRef s("12345");

  size_t n = s.count_while(
      [](char c) { return isdigit(static_cast<unsigned char>(c)) != 0; });

  EXPECT_EQ(n, s.length());
}

TEST(StringRefTest, CountWhileNone) {
  StringRef s("abc");

  size_t n = s.count_while(
      [](char c) { return isdigit(static_cast<unsigned char>(c)) != 0; });

  EXPECT_EQ(n, 0u);
}

TEST(StringRefTest, CountWhileEmpty) {
  StringRef s("");

  size_t n = s.count_while([](char c) { return c == 'a'; });

  EXPECT_EQ(n, 0u);
}

//===----------------------------------------------------------------------===//
// find_if
//===----------------------------------------------------------------------===//

TEST(StringRefTest, FindIfDigit) {
  StringRef s("abc123");

  size_t i = s.find_if(
      [](char c) { return isdigit(static_cast<unsigned char>(c)) != 0; });

  EXPECT_EQ(i, 3u);
}

TEST(StringRefTest, FindIfFirstChar) {
  StringRef s("hello");

  size_t i = s.find_if([](char c) { return c == 'h'; });

  EXPECT_EQ(i, 0u);
}

TEST(StringRefTest, FindIfLastChar) {
  StringRef s("hello");

  size_t i = s.find_if([](char c) { return c == 'o'; });

  EXPECT_EQ(i, 4u);
}

TEST(StringRefTest, FindIfNoMatch) {
  StringRef s("hello");

  size_t i = s.find_if(
      [](char c) { return isdigit(static_cast<unsigned char>(c)) != 0; });

  EXPECT_EQ(i, StringRef::npos);
}

TEST(StringRefTest, FindIfEmpty) {
  StringRef s("");

  size_t i = s.find_if([](char c) { return c == 'a'; });

  EXPECT_EQ(i, StringRef::npos);
}

//===----------------------------------------------------------------------===//
// find_if_not
//===----------------------------------------------------------------------===//

TEST(StringRefTest, FindIfNotDigit) {
  StringRef s("123abc");

  size_t i = s.find_if_not(
      [](char c) { return isdigit(static_cast<unsigned char>(c)) != 0; });

  EXPECT_EQ(i, 3u);
}

TEST(StringRefTest, FindIfNotAllMatch) {
  StringRef s("12345");

  size_t i = s.find_if_not(
      [](char c) { return isdigit(static_cast<unsigned char>(c)) != 0; });

  EXPECT_EQ(i, StringRef::npos);
}

TEST(StringRefTest, FindIfNotNoneMatch) {
  StringRef s("abc");

  size_t i = s.find_if_not(
      [](char c) { return isdigit(static_cast<unsigned char>(c)) != 0; });

  EXPECT_EQ(i, 0u);
}

TEST(StringRefTest, FindIfNotEmpty) {
  StringRef s("");

  size_t i = s.find_if_not([](char c) { return c == 'a'; });

  EXPECT_EQ(i, StringRef::npos);
}

//===----------------------------------------------------------------------===//
// skip_space
//===----------------------------------------------------------------------===//

TEST(StringRefTest, SkipSpace) {
  StringRef s("   hello");

  s.skip_space();

  EXPECT_TRUE(equals(s, "hello"));
}

TEST(StringRefTest, SkipSpaceNoSpaces) {
  StringRef s("hello");

  s.skip_space();

  EXPECT_TRUE(equals(s, "hello"));
}

TEST(StringRefTest, SkipSpaceAllSpaces) {
  StringRef s("     ");

  s.skip_space();

  EXPECT_EQ(s.length(), 0u);
}

TEST(StringRefTest, SkipSpaceOnlyLeading) {
  StringRef s("  hello world  ");

  s.skip_space();

  EXPECT_TRUE(equals(s, "hello world  "));
}

TEST(StringRefTest, SkipSpaceWithTabs) {
  StringRef s("\t\n  hello");

  s.skip_space();

  EXPECT_TRUE(equals(s, "hello"));
}

//===----------------------------------------------------------------------===//
// take_while
//===----------------------------------------------------------------------===//

TEST(StringRefTest, TakeWhileDigits) {
  StringRef s("123abc");

  StringRef digits = s.take_while([](char c) {
    return static_cast<bool>(isdigit(static_cast<unsigned char>(c)));
  });

  EXPECT_EQ(digits.length(), 3u);
  EXPECT_TRUE(equals(digits, "123"));
  // Original unchanged
  EXPECT_EQ(s.length(), 6u);
}

TEST(StringRefTest, TakeWhileAlpha) {
  StringRef s("hello123");

  StringRef alpha = s.take_while([](char c) {
    return static_cast<bool>(isalpha(static_cast<unsigned char>(c)));
  });

  EXPECT_EQ(alpha.length(), 5u);
  EXPECT_TRUE(equals(alpha, "hello"));
}

TEST(StringRefTest, TakeWhileNone) {
  StringRef s("123abc");

  StringRef result = s.take_while([](char c) {
    return static_cast<bool>(isalpha(static_cast<unsigned char>(c)));
  });

  EXPECT_EQ(result.length(), 0u);
}

TEST(StringRefTest, TakeWhileAll) {
  StringRef s("hello");

  StringRef result = s.take_while([](char c) {
    return static_cast<bool>(isalpha(static_cast<unsigned char>(c)));
  });

  EXPECT_EQ(result.length(), 5u);
  EXPECT_TRUE(equals(result, "hello"));
}

//===----------------------------------------------------------------------===//
// Integration / Complex Scenarios
//===----------------------------------------------------------------------===//

TEST(StringRefTest, ParseKeyValuePair) {
  StringRef s("key=value");

  StringRef key = s.take_while([](char c) { return c != '='; });
  s.drop_front(key.length());
  s.consume_front("=");

  EXPECT_EQ(key.length(), 3u);
  EXPECT_TRUE(equals(key, "key"));
  EXPECT_TRUE(equals(s, "value"));
}

TEST(StringRefTest, ParseCommaSeparated) {
  StringRef s("1,2,3");
  int values[3] = {0, 0, 0};
  int count = 0;

  while (s.length() > 0 && count < 3) {
    s.consume_integer(values[count++]);
    s.consume_front(",");
  }

  EXPECT_EQ(count, 3);
  EXPECT_EQ(values[0], 1);
  EXPECT_EQ(values[1], 2);
  EXPECT_EQ(values[2], 3);
}

TEST(StringRefTest, ParseWithWhitespace) {
  StringRef s("  hello  world  ");

  s.skip_space();
  StringRef word1 = s.take_while([](char c) { return c != ' '; });
  s.drop_front(word1.length());
  s.skip_space();
  StringRef word2 = s.take_while([](char c) { return c != ' '; });

  EXPECT_EQ(word1.length(), 5u);
  EXPECT_TRUE(equals(word1, "hello"));
  EXPECT_EQ(word2.length(), 5u);
  EXPECT_TRUE(equals(word2, "world"));
}

} // namespace
