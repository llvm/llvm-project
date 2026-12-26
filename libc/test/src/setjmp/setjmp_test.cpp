//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for setjmp and longjmp.
///
//===----------------------------------------------------------------------===//

#include "hdr/limits_macros.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/setjmp/longjmp.h"
#include "src/setjmp/setjmp_impl.h"
#include "test/UnitTest/Test.h"

namespace {

constexpr int MAX_LOOP = 123;
int longjmp_called = 0;

void jump_back(jmp_buf buf, int n) {
  longjmp_called++;
  LIBC_NAMESPACE::longjmp(buf, n); // Will return |n| out of setjmp
}

TEST(LlvmLibcSetJmpTest, SetAndJumpBack) {
  jmp_buf buf;
  longjmp_called = 0;

  // Local variables in setjmp scope should be declared volatile.
  volatile int n = 0;
  // The first time setjmp is called, it should return 0.
  // Subsequent calls will return the value passed to jump_back below.
  if (LIBC_NAMESPACE::setjmp(buf) <= MAX_LOOP) {
    n = n + 1;
    jump_back(buf, n);
  }
  ASSERT_EQ(longjmp_called, n);
  ASSERT_EQ(n, MAX_LOOP + 1);
}

TEST(LlvmLibcSetJmpTest, SetAndJumpBackValOne) {
  jmp_buf buf;
  longjmp_called = 0;

  int val = LIBC_NAMESPACE::setjmp(buf);
  if (val == 0)
    jump_back(buf, val);

  ASSERT_EQ(longjmp_called, 1);
  ASSERT_EQ(val, 1);
}

// Returns |value| by way of memory that the compiler has to read back, so that
// it has to treat the result as unknown.
template <typename T> LIBC_NOINLINE T opaque(T value) {
  volatile T result = value;
  return result;
}

struct CallOutcome {
  // What the called function returned.
  int result;
  // How many of the values held across the call were different after it.
  int changed_values;
};

// The functions that call_holding_values calls. They set |buf| as a jump
// target, jump to it with |val|, or do both.
using JmpBufUser = int(jmp_buf buf, int val);

// Calls |user| while holding twelve values of type T that are checked after
// the call. No target that implements setjmp has more callee-saved registers
// than that for integers or for floating-point numbers, so an optimizing
// compiler holds values in all of those registers and on the stack. Each value
// is checked with a call of its own, which stops the compiler from moving the
// values out of the registers to compare them as vectors. The values depend on
// |seed|, so that nested calls can hold different values.
template <typename T>
LIBC_NOINLINE CallOutcome call_holding_values(int seed, JmpBufUser *user,
                                              jmp_buf buf, int val) {
  T v0 = opaque(static_cast<T>(seed + 0));
  T v1 = opaque(static_cast<T>(seed + 1));
  T v2 = opaque(static_cast<T>(seed + 2));
  T v3 = opaque(static_cast<T>(seed + 3));
  T v4 = opaque(static_cast<T>(seed + 4));
  T v5 = opaque(static_cast<T>(seed + 5));
  T v6 = opaque(static_cast<T>(seed + 6));
  T v7 = opaque(static_cast<T>(seed + 7));
  T v8 = opaque(static_cast<T>(seed + 8));
  T v9 = opaque(static_cast<T>(seed + 9));
  T v10 = opaque(static_cast<T>(seed + 10));
  T v11 = opaque(static_cast<T>(seed + 11));
  CallOutcome outcome = {user(buf, val), 0};
  outcome.changed_values += opaque(v0) != static_cast<T>(seed + 0);
  outcome.changed_values += opaque(v1) != static_cast<T>(seed + 1);
  outcome.changed_values += opaque(v2) != static_cast<T>(seed + 2);
  outcome.changed_values += opaque(v3) != static_cast<T>(seed + 3);
  outcome.changed_values += opaque(v4) != static_cast<T>(seed + 4);
  outcome.changed_values += opaque(v5) != static_cast<T>(seed + 5);
  outcome.changed_values += opaque(v6) != static_cast<T>(seed + 6);
  outcome.changed_values += opaque(v7) != static_cast<T>(seed + 7);
  outcome.changed_values += opaque(v8) != static_cast<T>(seed + 8);
  outcome.changed_values += opaque(v9) != static_cast<T>(seed + 9);
  outcome.changed_values += opaque(v10) != static_cast<T>(seed + 10);
  outcome.changed_values += opaque(v11) != static_cast<T>(seed + 11);
  return outcome;
}

constexpr int OUTER_SEED = 1;
constexpr int NESTED_SEED = 100;

LIBC_NOINLINE int jump(jmp_buf buf, int val) {
  LIBC_NAMESPACE::longjmp(buf, val);
  return 0;
}

LIBC_NOINLINE int jump_holding_floats(jmp_buf buf, int val) {
  return call_holding_values<double>(NESTED_SEED, jump, buf, val).result;
}

// Jumps to |buf| with |val| from below two frames that hold values of their
// own, so that the stack pointer and the callee-saved registers no longer have
// the contents they had when |buf| was set.
LIBC_NOINLINE int jump_from_nested_frames(jmp_buf buf, int val) {
  return call_holding_values<long>(NESTED_SEED, jump_holding_floats, buf, val)
      .result;
}

LIBC_NOINLINE int set_without_jump(jmp_buf buf, int) {
  return LIBC_NAMESPACE::setjmp(buf);
}

// Everything that this function needs after setjmp has returned is volatile,
// which keeps it on the stack. If this function held it in callee-saved
// registers, it would put its caller's contents back into those registers
// before returning, and the caller could not tell whether longjmp had restored
// them.
LIBC_NOINLINE int set_and_jump_from_nested_frames(jmp_buf buf, int val) {
  auto *volatile target = buf;
  volatile int jump_val = val;
  volatile int result = LIBC_NAMESPACE::setjmp(target);
  if (result == 0)
    jump_from_nested_frames(target, jump_val);
  return result;
}

// Receives a jump with |val| + 1 at a target of its own and then jumps on to
// |outer| with |val|, the way an error handler passes an error on to the
// handler outside it.
LIBC_NOINLINE int jump_via_inner_target(jmp_buf outer, int val) {
  jmp_buf inner;
  volatile int inner_result = LIBC_NAMESPACE::setjmp(inner);
  if (inner_result == 0)
    jump_from_nested_frames(inner, val + 1);
  return jump_from_nested_frames(outer, inner_result - 1);
}

// Calls setjmp and longjmp through pointers that the compiler has to load at
// run time, which makes the calls indirect like calls through a PLT. Targets
// that restrict indirect branches, such as AArch64 with BTI, only accept such
// calls if the functions start with a landing pad. The call through |set_ptr|
// does not tell the compiler that it can return twice, so everything that is
// needed after it is volatile.
LIBC_NOINLINE int set_and_jump_through_pointers(int val) {
  int (*volatile set_ptr)(jmp_buf) = LIBC_NAMESPACE::setjmp;
  void (*volatile jump_ptr)(jmp_buf, int) = LIBC_NAMESPACE::longjmp;
  jmp_buf buf;
  volatile int jump_val = val;
  volatile int result = set_ptr(buf);
  if (result == 0)
    jump_ptr(buf, jump_val);
  return result;
}

TEST(LlvmLibcSetJmpTest, SetWithoutJumpKeepsCallerValues) {
  jmp_buf buf;
  CallOutcome integers =
      call_holding_values<long>(OUTER_SEED, set_without_jump, buf, 0);
  EXPECT_EQ(integers.result, 0);
  EXPECT_EQ(integers.changed_values, 0);
  CallOutcome floats =
      call_holding_values<double>(OUTER_SEED, set_without_jump, buf, 0);
  EXPECT_EQ(floats.result, 0);
  EXPECT_EQ(floats.changed_values, 0);
}

TEST(LlvmLibcSetJmpTest, JumpRestoresCallerIntegers) {
  jmp_buf buf;
  CallOutcome outcome = call_holding_values<long>(
      OUTER_SEED, set_and_jump_from_nested_frames, buf, 42);
  EXPECT_EQ(outcome.result, 42);
  EXPECT_EQ(outcome.changed_values, 0);
}

// TODO(https://github.com/llvm/llvm-project/issues/94061): Enable this test on
// 32-bit Arm once setjmp and longjmp save and restore the floating-point
// registers there.
#ifndef LIBC_TARGET_ARCH_IS_ARM
TEST(LlvmLibcSetJmpTest, JumpRestoresCallerFloats) {
  jmp_buf buf;
  CallOutcome outcome = call_holding_values<double>(
      OUTER_SEED, set_and_jump_from_nested_frames, buf, 42);
  EXPECT_EQ(outcome.result, 42);
  EXPECT_EQ(outcome.changed_values, 0);
}
#endif // LIBC_TARGET_ARCH_IS_ARM

TEST(LlvmLibcSetJmpTest, JumpRestoresFrameWithDynamicAllocation) {
  // The compiler cannot tell how large this allocation is, so on targets with
  // a frame pointer it has to find the other variables of this function
  // through that register.
  unsigned size = opaque(64U);
  volatile unsigned char *block =
      static_cast<unsigned char *>(__builtin_alloca(size));
  block[0] = 1;
  block[size - 1] = 2;

  jmp_buf buf;
  volatile int result = LIBC_NAMESPACE::setjmp(buf);
  if (result == 0)
    jump_from_nested_frames(buf, 42);
  EXPECT_EQ(result, 42);
  EXPECT_EQ(block[0], static_cast<unsigned char>(1));
  EXPECT_EQ(block[size - 1], static_cast<unsigned char>(2));
}

TEST(LlvmLibcSetJmpTest, JumpValueIsReturnedBySetJmp) {
  jmp_buf buf;
  // setjmp cannot return 0 after a jump, so longjmp turns 0 into 1.
  EXPECT_EQ(set_and_jump_from_nested_frames(buf, 0), 1);
  EXPECT_EQ(set_and_jump_from_nested_frames(buf, 1), 1);
  EXPECT_EQ(set_and_jump_from_nested_frames(buf, 42), 42);
  EXPECT_EQ(set_and_jump_from_nested_frames(buf, -1), -1);
  EXPECT_EQ(set_and_jump_from_nested_frames(buf, INT_MAX), INT_MAX);
  EXPECT_EQ(set_and_jump_from_nested_frames(buf, INT_MIN), INT_MIN);
}

TEST(LlvmLibcSetJmpTest, JumpToOuterTargetAfterInnerTarget) {
  jmp_buf outer;
  volatile int result = LIBC_NAMESPACE::setjmp(outer);
  if (result == 0)
    jump_via_inner_target(outer, 42);
  EXPECT_EQ(result, 42);
}

TEST(LlvmLibcSetJmpTest, CallThroughFunctionPointers) {
  EXPECT_EQ(set_and_jump_through_pointers(42), 42);
  EXPECT_EQ(set_and_jump_through_pointers(0), 1);
}

} // namespace
