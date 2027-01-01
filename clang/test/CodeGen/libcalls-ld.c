// llvm-gcc -O1+ should run simplify libcalls, O0 shouldn't
// and -fno-builtins shouldn't.
// -fno-math-errno should emit an llvm intrinsic, -fmath-errno should not.
// RUN: %clang_cc1 %s -emit-llvm -fno-math-errno -o - | FileCheck --check-prefix=INTRINSIC %s
// RUN: %clang_cc1 %s -emit-llvm -fmath-errno -o - | FileCheck --check-prefix=CALL %s
// RUN: %clang_cc1 %s -emit-llvm -O1 -o - | FileCheck --check-prefix=LDEXP %s
// RUN: %clang_cc1 %s -emit-llvm -O3 -fno-builtin -o - | FileCheck --check-prefix=CALL %s

// INTRINSIC: call{{.*}}exp2.{{.*}}f
// CALL: call{{.*}}exp2l
// LDEXP: call{{.*}}ldexp

// clang doesn't support this yet.
// XFAIL: *

// If this fails for you because your target doesn't support long double,
// please xfail the test.

long double exp2l(long double);

long double t4(unsigned char x) {
  return exp2l(x);
}
