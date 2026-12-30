// RUN: %clangxx_tsan -O1 %s -o %t && %run %t 2>&1 | FileCheck %s

// Checks the values returned and stored by the max/min atomic operations,
// called both through the interface and through the __atomic_fetch_max and
// __atomic_fetch_min builtins, which the compiler instruments into calls to
// the interface. The operands -1 and 1 give different results for the signed
// and the unsigned operations.

#include "test.h"
#include <sanitizer/tsan_interface_atomic.h>

static int failures;

template <typename T>
static void Check(const char *name, int bits, T (*op)(volatile T *, T, int),
                  T initial, T operand, T expected) {
  volatile T x = initial;
  T old = op(&x, operand, __tsan_memory_order_seq_cst);
  if (old != initial || x != expected) {
    fprintf(stderr, "FAIL: %s%d\n", name, bits);
    failures++;
  }
}

#define TEST_INTERFACE(T, bits)                                                \
  do {                                                                         \
    Check<T>("max", bits, __tsan_atomic##bits##_fetch_max, -1, 1, 1);          \
    Check<T>("max", bits, __tsan_atomic##bits##_fetch_max, 1, -1, 1);          \
    Check<T>("min", bits, __tsan_atomic##bits##_fetch_min, -1, 1, -1);         \
    Check<T>("min", bits, __tsan_atomic##bits##_fetch_min, 1, -1, -1);         \
    Check<T>("umax", bits, __tsan_atomic##bits##_fetch_umax, -1, 1, -1);       \
    Check<T>("umax", bits, __tsan_atomic##bits##_fetch_umax, 1, -1, -1);       \
    Check<T>("umin", bits, __tsan_atomic##bits##_fetch_umin, -1, 1, 1);        \
    Check<T>("umin", bits, __tsan_atomic##bits##_fetch_umin, 1, -1, 1);        \
  } while (0)

template <typename T> static T BuiltinMax(volatile T *a, T v, int mo) {
  return __atomic_fetch_max(a, v, __ATOMIC_SEQ_CST);
}

template <typename T> static T BuiltinMin(volatile T *a, T v, int mo) {
  return __atomic_fetch_min(a, v, __ATOMIC_SEQ_CST);
}

// The builtins pick the signed or unsigned operation from the type of T.
template <typename T> static void TestBuiltins(int bits, bool is_signed) {
  T minus_one = (T)-1;
  if (is_signed) {
    Check<T>("builtin max", bits, BuiltinMax<T>, minus_one, 1, 1);
    Check<T>("builtin min", bits, BuiltinMin<T>, 1, minus_one, minus_one);
  } else {
    Check<T>("builtin umax", bits, BuiltinMax<T>, 1, minus_one, minus_one);
    Check<T>("builtin umin", bits, BuiltinMin<T>, minus_one, 1, 1);
  }
}

int main() {
  TEST_INTERFACE(__tsan_atomic8, 8);
  TEST_INTERFACE(__tsan_atomic16, 16);
  TEST_INTERFACE(__tsan_atomic32, 32);
  TEST_INTERFACE(__tsan_atomic64, 64);
#if __TSAN_HAS_INT128
  TEST_INTERFACE(__tsan_atomic128, 128);
#endif

  TestBuiltins<signed char>(8, true);
  TestBuiltins<short>(16, true);
  TestBuiltins<int>(32, true);
  TestBuiltins<long long>(64, true);
  TestBuiltins<unsigned char>(8, false);
  TestBuiltins<unsigned short>(16, false);
  TestBuiltins<unsigned int>(32, false);
  TestBuiltins<unsigned long long>(64, false);

  fprintf(stderr, "DONE: %d failures\n", failures);
  return failures != 0;
}

// CHECK-NOT: FAIL
// CHECK: DONE: 0 failures
