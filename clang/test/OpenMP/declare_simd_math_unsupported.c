// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -ffast-math -emit-llvm %s -o - | FileCheck %s

// Calls whose scalar signature cannot be vectorized must not get a mapping.
// Clang used to crash on the complex and variadic cases and used to attach
// mappings that name a variant with a different signature.

// A complex type cannot be a vector element type.
#pragma omp declare simd notinbranch
float _Complex cexpf(float _Complex);
float _Complex complex_call(float _Complex z) { return cexpf(z); }

// Variadic functions have no vector function type.
#pragma omp declare simd
int printf(const char *, ...);
int printf_call(void) { return printf("hi"); }

// The mapped symbol already exists with another signature.
#pragma omp declare simd notinbranch
double sin(double);
float collide(double) __asm__("_ZGVbN2v_sin");
float collide(double x) { return (float)x; }
double collision_call(double x) { return sin(x); }

// The call goes through a function pointer with a different signature.
double mismatch_call(double x) {
  return ((double (*)(double, double))sin)(x, 0.0);
}

// no_builtin on the caller disables the mapping. Use a separate function not
// poisoned by collide above, with a positive control call.
#pragma omp declare simd notinbranch
double acosh(double);
__attribute__((no_builtin("acosh"))) double no_builtin_acosh(double x) {
  return acosh(x);
}
__attribute__((no_builtin)) double no_builtin_all(double x) {
  return acosh(x);
}
double acosh_ok(double x) { return acosh(x); }

// A function renamed with an asm label is not the C library function.
#pragma omp declare simd notinbranch
double cos(double) __asm__("custom_cos");
double asm_label_call(double x) { return cos(x); }

// CHECK-LABEL: define{{.*}} @complex_call(
// CHECK-NOT: "vector-function-abi-variant"
// CHECK-LABEL: define{{.*}} @collision_call(
// CHECK: call{{.*}} double @llvm.sin.f64(
// CHECK-LABEL: define{{.*}} @acosh_ok(
// CHECK: call{{.*}} double @acosh({{.*}}) #[[MAPPED:[0-9]+]]
// CHECK-LABEL: define{{.*}} @asm_label_call(
// CHECK-NOT: "vector-function-abi-variant"
// CHECK-DAG: attributes #[[MAPPED]] = {{.*}}"vector-function-abi-variant"="_ZGVbN2v_acosh"
