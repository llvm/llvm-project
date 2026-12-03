//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for compiler optimization hint macros.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/optional.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/macros/optimization.h"
#include "test/UnitTest/Test.h"

namespace {

struct ExplicitBool {
  int value;
  constexpr explicit operator bool() const { return value != 0; }
};

struct NonConstExplicitBool {
  int value;
  constexpr explicit operator bool() { return value != 0; }
};

struct NonCopyableExplicitBool {
  int value;
  constexpr explicit NonCopyableExplicitBool(int v) : value(v) {}
  NonCopyableExplicitBool(const NonCopyableExplicitBool &) = delete;
  NonCopyableExplicitBool &operator=(const NonCopyableExplicitBool &) = delete;
  constexpr explicit operator bool() const { return value != 0; }
};

struct Bitfield {
  unsigned flag : 1;
};

} // namespace

TEST(LlvmLibcOptimizationTest, LikelyUnlikelyReturnTypeAndConstexpr) {
  namespace cpp = LIBC_NAMESPACE::cpp;

  static_assert(cpp::is_same_v<decltype(LIBC_LIKELY(true)), bool>,
                "LIBC_LIKELY must evaluate to bool");
  static_assert(cpp::is_same_v<decltype(LIBC_UNLIKELY(false)), bool>,
                "LIBC_UNLIKELY must evaluate to bool");
  static_assert(cpp::is_same_v<decltype(LIBC_LIKELY(42)), bool>,
                "LIBC_LIKELY(int) must evaluate to bool");
  static_assert(cpp::is_same_v<decltype(LIBC_UNLIKELY(ExplicitBool{1})), bool>,
                "LIBC_UNLIKELY(ExplicitBool) must evaluate to bool");

  static_assert(LIBC_LIKELY(true));
  static_assert(!LIBC_LIKELY(false));
  static_assert(LIBC_UNLIKELY(true));
  static_assert(!LIBC_UNLIKELY(false));
  static_assert(LIBC_LIKELY(42));
  static_assert(!LIBC_LIKELY(0));
  static_assert(LIBC_UNLIKELY(-1));
  static_assert(!LIBC_UNLIKELY(0));
  static_assert(LIBC_LIKELY(ExplicitBool{7}));
  static_assert(!LIBC_UNLIKELY(ExplicitBool{0}));
}

TEST(LlvmLibcOptimizationTest, LikelyUnlikelyContextualBoolTypes) {
  int x = 1;
  int *non_null = &x;
  int *null_ptr = nullptr;

  EXPECT_TRUE(LIBC_LIKELY(true));
  EXPECT_FALSE(LIBC_LIKELY(false));
  EXPECT_TRUE(LIBC_UNLIKELY(true));
  EXPECT_FALSE(LIBC_UNLIKELY(false));

  EXPECT_TRUE(LIBC_LIKELY(42));
  EXPECT_TRUE(LIBC_UNLIKELY(-3));
  EXPECT_FALSE(LIBC_LIKELY(0));
  EXPECT_FALSE(LIBC_UNLIKELY(0));

  EXPECT_TRUE(LIBC_LIKELY(non_null));
  EXPECT_FALSE(LIBC_LIKELY(null_ptr));
  EXPECT_TRUE(LIBC_UNLIKELY(non_null));
  EXPECT_FALSE(LIBC_UNLIKELY(null_ptr));

  ExplicitBool eb_true{1};
  ExplicitBool eb_false{0};
  EXPECT_TRUE(LIBC_LIKELY(eb_true));
  EXPECT_FALSE(LIBC_LIKELY(eb_false));
  EXPECT_TRUE(LIBC_UNLIKELY(eb_true));
  EXPECT_FALSE(LIBC_UNLIKELY(eb_false));

  NonConstExplicitBool ncb_true{2};
  NonConstExplicitBool ncb_false{0};
  EXPECT_TRUE(LIBC_LIKELY(ncb_true));
  EXPECT_FALSE(LIBC_LIKELY(ncb_false));
  EXPECT_TRUE(LIBC_UNLIKELY(ncb_true));
  EXPECT_FALSE(LIBC_UNLIKELY(ncb_false));

  NonCopyableExplicitBool nc_true{1};
  NonCopyableExplicitBool nc_false{0};
  EXPECT_TRUE(LIBC_LIKELY(nc_true));
  EXPECT_FALSE(LIBC_LIKELY(nc_false));
  EXPECT_TRUE(LIBC_UNLIKELY(nc_true));
  EXPECT_FALSE(LIBC_UNLIKELY(nc_false));

  LIBC_NAMESPACE::cpp::optional<int> engaged(5);
  LIBC_NAMESPACE::cpp::optional<int> empty;
  EXPECT_TRUE(LIBC_LIKELY(engaged));
  EXPECT_FALSE(LIBC_LIKELY(empty));
  EXPECT_TRUE(LIBC_UNLIKELY(engaged));
  EXPECT_FALSE(LIBC_UNLIKELY(empty));

  Bitfield bf_set{1};
  Bitfield bf_clear{0};
  EXPECT_TRUE(LIBC_LIKELY(bf_set.flag));
  EXPECT_FALSE(LIBC_LIKELY(bf_clear.flag));
  EXPECT_TRUE(LIBC_UNLIKELY(bf_set.flag));
  EXPECT_FALSE(LIBC_UNLIKELY(bf_clear.flag));

  volatile bool v_true = true;
  volatile bool v_false = false;
  EXPECT_TRUE(LIBC_LIKELY(v_true));
  EXPECT_FALSE(LIBC_LIKELY(v_false));
  EXPECT_TRUE(LIBC_UNLIKELY(v_true));
  EXPECT_FALSE(LIBC_UNLIKELY(v_false));
}

TEST(LlvmLibcOptimizationTest, LikelyUnlikelyEvaluatesOnce) {
  int calls = 0;
  auto step = [&](int result) {
    ++calls;
    return result;
  };

  EXPECT_TRUE(LIBC_LIKELY(step(2)));
  EXPECT_EQ(calls, 1);

  EXPECT_FALSE(LIBC_LIKELY(step(0)));
  EXPECT_EQ(calls, 2);

  EXPECT_TRUE(LIBC_UNLIKELY(step(3)));
  EXPECT_EQ(calls, 3);

  EXPECT_FALSE(LIBC_UNLIKELY(step(0)));
  EXPECT_EQ(calls, 4);
}
