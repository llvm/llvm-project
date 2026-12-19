//===-- CastTest.cpp --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests that pointers have the expected nullability state propagated across
// casts. The tests check the analysis state directly (vs tests for emitted
// diagnostics).
//
//===----------------------------------------------------------------------===//

#include "CheckNullabilityState.h"
#include "clang/Basic/Specifiers.h"
#include "gtest/gtest.h"

namespace clang::dataflow::nullability {
namespace {

TEST(NullabilityCastTest, BitCast) {
  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target(int local) {
      void *v = &local;
      int *target_p = static_cast<int *>(v);
      // [[check]]
    }
  )cc"),
            NullabilityKind::NonNull);
}

TEST(NullabilityCastTest, ArrayToPointerDecay) {
  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target() {
      int arr[3] = {1, 2, 3};
      int *target_p = arr;
      // [[check]]
    }
  )cc"),
            NullabilityKind::NonNull);
}

TEST(NullabilityCastTest, FunctionToPointerDecay) {
  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void foo();
    void target() {
      void (*target_p)() = foo;
      // [[check]]
    }
  )cc"),
            NullabilityKind::NonNull);
}

TEST(NullabilityCastTest, ReinterpretCastPreservesNullState) {
  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target(int *_Nonnull p) {
      long *target_p = reinterpret_cast<long *>(p);
      // [[check]]
    }
  )cc"),
            NullabilityKind::NonNull);

  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target(int *_Nullable p) {
      long *target_p = reinterpret_cast<long *>(p);
      // [[check]]
    }
  )cc"),
            NullabilityKind::Nullable);

  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target(int *p) {
      long *target_p = reinterpret_cast<long *>(p);
      // [[check]]
    }
  )cc"),
            NullabilityKind::Unspecified);

  // Flow-sensitive null-state from `&local` and `nullptr` survives the cast.
  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target() {
      int local = 0;
      int *p = &local;
      long *target_p = reinterpret_cast<long *>(p);
      // [[check]]
    }
  )cc"),
            NullabilityKind::NonNull);

  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target() {
      int *p = nullptr;
      long *target_p = reinterpret_cast<long *>(p);
      // [[check]]
    }
  )cc"),
            NullabilityKind::Nullable);
}

TEST(NullabilityCastTest, ReinterpretCastDifferentPointeeTypeMemberAccess) {
  // Check that when the operand and result of a `reinterpret_cast` have
  // different pointee types (`void *` -> a class type), only the null-state is
  // copied and not the operand's pointee storage location. In the Clang
  // dataflow framework, StorageLocations are typed and have modeled fields, so
  // accessing a field of the result pointer should work.
  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    struct T {
      int *_Nullable field;
    };
    void target(void *_Nonnull object) {
      T *target_p = reinterpret_cast<T *>(object);
      target_p->field = nullptr;
      // [[check]]
    }
  )cc"),
            NullabilityKind::NonNull);
}

TEST(NullabilityCastTest, LValueBitCast) {
  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target(int *_Nonnull p) {
      long *target_p = reinterpret_cast<long *&>(p);
      // [[check]]
    }
  )cc"),
            NullabilityKind::NonNull);

  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target(int *_Nullable p) {
      long *target_p = reinterpret_cast<long *&>(p);
      // [[check]]
    }
  )cc"),
            NullabilityKind::Nullable);

  // FIXME: Assigning through an lvalue bitcast does not currently update the
  // underlying variable because the source and destination don't share a
  // StorageLocation (a limitation of the framework's typed StorageLocations).
  EXPECT_EQ(evaluateNullabilityAtCheck(R"cc(
    void target(int *target_p) {
      reinterpret_cast<char *&>(target_p) = nullptr;
      // [[check]]
    }
  )cc"),
            NullabilityKind::Unspecified);
}

} // namespace
} // namespace clang::dataflow::nullability
