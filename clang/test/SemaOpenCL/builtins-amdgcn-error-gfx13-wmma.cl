// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu13.10-- -verify -emit-llvm -o - %s

typedef float v2f __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));

void test_amdgcn_wmma_f32_16x16x4_f32(global v8f* out, v2f a, v2f b, v8f c)
{
  *out = __builtin_amdgcn_wmma_f32_16x16x4_f32(0, a, 0, b, 0, c, false, false); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x4_f32' needs target feature wmma-16x16x4-f32-insts}}
}
