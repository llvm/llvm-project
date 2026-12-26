// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu12.50-- -verify -S -o - %s
// RUN: %clang_cc1 -triple amdgpu12.5-- -verify -S -o - %s

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

void test(global half *hout, global __bf16 *bfout, float a) {
  *hout = __builtin_amdgcn_exp_f16_f32(a); // expected-error {{'__builtin_amdgcn_exp_f16_f32' needs target feature half-precision-exp-insts}}
  *bfout = __builtin_amdgcn_exp_bf16_f32(a); // expected-error {{'__builtin_amdgcn_exp_bf16_f32' needs target feature half-precision-exp-insts}}
}
