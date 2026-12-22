// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -ffp-exception-behavior=strict -DTEST_STRICT -fclangir -emit-cir -verify %s -o %t

#ifdef TEST_STRICT
double strict_canonicalize(double x) {
  // expected-error@+1 {{unimplemented builtin call: __builtin_elementwise_canonicalize}}
  return __builtin_elementwise_canonicalize(x);
}
#else
typedef float float4 __attribute__((ext_vector_type(4)));

float scalar(float x) {
  // CIR-LABEL: cir.func{{.*}} @scalar(
  // CIR: cir.call_llvm_intrinsic "canonicalize" %{{.*}} : (!cir.float) -> !cir.float
  // LLVM-LABEL: define{{.*}} @scalar(
  // LLVM: call float @llvm.canonicalize.f32(float
  return __builtin_canonicalizef(x);
}

_Float16 half_precision(_Float16 x) {
  // CIR-LABEL: cir.func{{.*}} @half_precision(
  // CIR: cir.call_llvm_intrinsic "canonicalize" %{{.*}} : (!cir.f16) -> !cir.f16
  // LLVM-LABEL: define{{.*}} @half_precision(
  // LLVM: call half @llvm.canonicalize.f16(half
  return __builtin_canonicalizef16(x);
}

long double extended(long double x) {
  // CIR-LABEL: cir.func{{.*}} @extended(
  // CIR: cir.call_llvm_intrinsic "canonicalize" %{{.*}} : (!cir.long_double<!cir.f80>) -> !cir.long_double<!cir.f80>
  // LLVM-LABEL: define{{.*}} @extended(
  // LLVM: call x86_fp80 @llvm.canonicalize.f80(x86_fp80
  return __builtin_canonicalizel(x);
}

double elementwise_scalar(double x) {
  // CIR-LABEL: cir.func{{.*}} @elementwise_scalar(
  // CIR: cir.call_llvm_intrinsic "canonicalize" %{{.*}} : (!cir.double) -> !cir.double
  // LLVM-LABEL: define{{.*}} @elementwise_scalar(
  // LLVM: call double @llvm.canonicalize.f64(double
  return __builtin_elementwise_canonicalize(x);
}

float4 elementwise_vector(float4 x) {
  // CIR-LABEL: cir.func{{.*}} @elementwise_vector(
  // CIR: cir.call_llvm_intrinsic "canonicalize" %{{.*}} : (!cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>
  // LLVM-LABEL: define{{.*}} @elementwise_vector(
  // LLVM: call <4 x float> @llvm.canonicalize.v4f32(<4 x float>
  return __builtin_elementwise_canonicalize(x);
}

double next_value(void);

double evaluate_once(void) {
  // CIR-LABEL: cir.func{{.*}} @evaluate_once(
  // CIR: [[VALUE:%[0-9]+]] = cir.call @next_value()
  // CIR-NOT: cir.call @next_value()
  // CIR: cir.call_llvm_intrinsic "canonicalize" [[VALUE]]
  // CIR-NOT: cir.call @next_value()
  // CIR: cir.return
  // LLVM-LABEL: define{{.*}} @evaluate_once(
  // LLVM: call double @llvm.canonicalize.f64(double
  return __builtin_canonicalize(next_value());
}
#endif
