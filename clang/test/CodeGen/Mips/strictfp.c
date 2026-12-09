// RUN: %clang_cc1 -triple mips64-unknown-linux-gnu -frounding-math \
// RUN:   -ffp-exception-behavior=strict -emit-llvm -o - %s -verify \
// RUN:   | FileCheck %s --check-prefixes=STRICT
// RUN: %clang_cc1 -triple mips-unknown-linux-gnu -frounding-math \
// RUN:   -ffp-exception-behavior=strict -emit-llvm -o - %s -verify \
// RUN:   | FileCheck %s --check-prefixes=STRICT
// expected-no-diagnostics

// STRICT-LABEL: define{{.*}} double @div(
// STRICT: call double @llvm.experimental.constrained.fdiv.f64(double 1.000000e+00, double 3.000000e+00, metadata !"round.dynamic", metadata !"fpexcept.strict")
double div(void) { return 1.0 / 3.0; }

// STRICT-LABEL: define{{.*}} float @fp_precise_1(
// STRICT: %[[M:.+]] = call float @llvm.experimental.constrained.fmul.f32(float {{.*}}, float {{.*}}, metadata !"round.dynamic", metadata !"fpexcept.strict")
// STRICT: call float @llvm.experimental.constrained.fadd.f32(float %[[M]], float {{.*}}, metadata !"round.dynamic", metadata !"fpexcept.strict")
float fp_precise_1(float a, float b, float c) {
  return a * b + c;
}
