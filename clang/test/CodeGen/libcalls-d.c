// llvm-gcc -O1+ should run simplify libcalls, O0 shouldn't
// and -fno-builtins shouldn't.
// -fno-math-errno should emit an llvm intrinsic, -fmath-errno should not.
// RUN: %clang_cc1 %s -emit-llvm -fno-math-errno -o - | FileCheck --check-prefix=INTRINSIC %s
// RUN: %clang_cc1 %s -emit-llvm -fmath-errno -o - | FileCheck --check-prefix=CALL %s
// RUN: %clang_cc1 %s -emit-llvm -O1 -o - | FileCheck --check-prefix=LDEXP %s
// RUN: %clang_cc1 %s -emit-llvm -O3 -fno-builtin -o - | FileCheck --check-prefix=CALL %s

// INTRINSIC: call{{.*}}exp2.f64
// CALL: call{{.*}}exp2
// LDEXP: call{{.*}}ldexp

// clang doesn't support this yet.
// XFAIL: *

double exp2(double);

double t4(unsigned char x) {
  return exp2(x);
}
