// RUN: %clang_cc1 -triple x86_64-linux-gnu -frounding-math -ffp-exception-behavior=strict -fclangir -emit-cir -o - %s | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-linux-gnu -frounding-math -ffp-exception-behavior=strict -fclangir -O2 -emit-llvm -o - %s | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-linux-gnu -frounding-math -ffp-exception-behavior=strict -O2 -emit-llvm -o - %s | FileCheck %s --check-prefix=LLVM

typedef float float4 __attribute__((ext_vector_type(4)));

double strict_scalar_pow(double base, double exponent) {
  // CIR-LABEL: cir.func {{.*}} @_Z17strict_scalar_powdd(
  // CIR: cir.pow %{{.*}}, %{{.*}} : !cir.double fenv<dynamic_rounding_mode = unknown, except_mode = unknown, strict_except = true>
  // LLVM-LABEL: define {{.*}} @_Z17strict_scalar_powdd(
  // LLVM: call double @llvm.experimental.constrained.pow.f64(double {{.*}}, double {{.*}}, metadata !"round.dynamic", metadata !"fpexcept.strict")
  return __builtin_elementwise_pow(base, exponent);
}

float4 strict_elementwise_pow(float4 a, float4 b) {
  // CIR-LABEL: cir.func {{.*}} @_Z22strict_elementwise_powDv4_fS_(
  // CIR: cir.pow %{{.*}}, %{{.*}} : !cir.vector<4 x !cir.float> fenv<dynamic_rounding_mode = unknown, except_mode = unknown, strict_except = true>
  // LLVM-LABEL: define {{.*}} @_Z22strict_elementwise_powDv4_fS_(
  // LLVM: call <4 x float> @llvm.experimental.constrained.pow.v4f32(<4 x float> {{.*}}, <4 x float> {{.*}}, metadata !"round.dynamic", metadata !"fpexcept.strict")
  return __builtin_elementwise_pow(a, b);
}
