// RUN: %clang_cc1 -cl-std=CL2.0 -O0 -triple amdgpu12.50-unknown-unknown -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu13.10-unknown-unknown -verify=exp -verify-directives -emit-llvm -o - %s -DUNSUPPORTED

// REQUIRES: amdgpu-registered-target

#ifdef UNSUPPORTED
void unsupported(void) {
  __builtin_amdgcn_s_wait_xcnt(0); // exp-error {{'__builtin_amdgcn_s_wait_xcnt' needs target feature wait-xcnt}}
}
#else
// CHECK-LABEL: @wait_xcnt(
// CHECK: call void @llvm.amdgcn.s.wait.xcnt(i16 0)
// CHECK: call void @llvm.amdgcn.s.wait.xcnt(i16 3)
void wait_xcnt(void) {
  __builtin_amdgcn_s_wait_xcnt(0);
  __builtin_amdgcn_s_wait_xcnt(3);
}
#endif
