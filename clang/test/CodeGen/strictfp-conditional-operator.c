// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=DEFAULT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -ffp-exception-behavior=strict \
// RUN:   -emit-llvm -o - %s | FileCheck %s --check-prefix=STRICT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -frounding-math \
// RUN:   -emit-llvm -o - %s | FileCheck %s --check-prefix=STRICT

// A conditional operator whose arms are constant expressions is emitted as a
// select.  That evaluates both arms, which is only valid if they fold in the
// floating-point environment in effect.  Otherwise each arm is a constrained
// operation that may raise exceptions, so it must only be evaluated when
// selected.

static const double huge = 1.0e300, tiny = 1.0e-300;

// DEFAULT-LABEL: define{{.*}} double @overflow_underflow(
// DEFAULT-NOT: br i1
// DEFAULT: select i1 %{{.*}}, double +inf, double 0.000000e+00
// STRICT-LABEL: define{{.*}} double @overflow_underflow(
// STRICT-NOT: select
// STRICT: br i1
// STRICT: call double @llvm.experimental.constrained.fmul.f64(double 1.000000e+300, double 1.000000e+300
// STRICT: call double @llvm.experimental.constrained.fmul.f64(double 1.000000e-300, double 1.000000e-300
// STRICT: phi double
double overflow_underflow(int c) {
  return c ? huge * huge : tiny * tiny;
}

// Arms that are exact fold in any floating-point environment, so a select
// is still fine.
// DEFAULT-LABEL: define{{.*}} double @exact(
// DEFAULT: select i1 %{{.*}}, double 6.000000e+00, double 1.000000e+00
// STRICT-LABEL: define{{.*}} double @exact(
// STRICT-NOT: br i1
// STRICT: select i1
double exact(int c) {
  return c ? 2.0 * 3.0 : 1.0;
}
