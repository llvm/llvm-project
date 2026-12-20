// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM

typedef float float4 __attribute__((ext_vector_type(4)));

double scalar_pow(double base, double exponent) {
  return __builtin_elementwise_pow(base, exponent);
}
// CIR-LABEL: cir.func {{.*}} @scalar_pow(
// CIR: cir.pow {{%.*}}, {{%.*}} : !cir.double loc
// LLVM-LABEL: define {{.*}} @scalar_pow(
// LLVM: call double @llvm.pow.f64(double {{%.*}}, double {{%.*}})

float4 vector_pow(float4 base, float4 exponent) {
  return __builtin_elementwise_pow(base, exponent);
}
// CIR-LABEL: cir.func {{.*}} @vector_pow(
// CIR: cir.pow {{%.*}}, {{%.*}} : !cir.vector<4 x !cir.float> loc
// LLVM-LABEL: define {{.*}} @vector_pow(
// LLVM: call <4 x float> @llvm.pow.v4f32(<4 x float> {{%.*}}, <4 x float> {{%.*}})

double strict_pow(double base, double exponent) {
#pragma STDC FENV_ACCESS ON
  return __builtin_elementwise_pow(base, exponent);
}
// CIR-LABEL: cir.func {{.*}} @strict_pow(
// CIR: cir.pow {{%.*}}, {{%.*}} : !cir.double fenv<dynamic_rounding_mode = unknown, except_mode = unknown, strict_except = true>
// LLVM-LABEL: define {{.*}} @strict_pow(
// LLVM: call double @llvm.experimental.constrained.pow.f64(double {{%.*}}, double {{%.*}}, metadata !"round.dynamic", metadata !"fpexcept.strict")
