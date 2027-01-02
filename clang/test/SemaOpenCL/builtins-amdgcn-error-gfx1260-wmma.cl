// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu12.60-unknown-unknown -verify -emit-llvm -o - %s
// RUN: %clang_cc1 -triple amdgpu12.5-unknown-unknown -verify -emit-llvm -o - %s

typedef float v16f __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef half v8h __attribute__((ext_vector_type(8)));
typedef half v16h __attribute__((ext_vector_type(16)));
typedef __bf16 v16bf16 __attribute__((ext_vector_type(16)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef int v16i __attribute__((ext_vector_type(16)));
typedef int v8i __attribute__((ext_vector_type(8)));

void test_unsupported(global v16f *out16f, global v8f *out8f, global v8h *out8h, global v8bf16 *out8bf16,
                      global v8i *out8i, v2f a2f, v2f b2f, v16bf16 a16bf16, v16bf16 b16bf16, v8i a8i,
                      v8i b8i, v16i a16i, v16i b16i, v16h a16h, v16h b16h, v8f c8f, v8h c8h, v8bf16 c8bf16,
                      v8i c8i, v16f c16f, int scale0, int scale1, long scale16_0, long scale16_1) {
  // The 16x16x4 F32 variant is supported on gfx1260.
  *out8f = __builtin_amdgcn_wmma_f32_16x16x4_f32(0, a2f, 0, b2f, 0, c8f, false, true);
  *out8f = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a16bf16, 0, b16bf16, 0, c8f, true, false); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x32_bf16' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8bf16 = __builtin_amdgcn_wmma_bf16_16x16x32_bf16(0, a16bf16, 0, b16bf16, 0, c8bf16, false, false); // expected-error {{'__builtin_amdgcn_wmma_bf16_16x16x32_bf16' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8bf16 = __builtin_amdgcn_wmma_bf16f32_16x16x32_bf16(0, a16bf16, 0, b16bf16, 0, c8f, false, true); // expected-error {{'__builtin_amdgcn_wmma_bf16f32_16x16x32_bf16' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x64_fp8_fp8(a8i, b8i, 0, c8f, true, true); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x64_fp8_fp8' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x64_fp8_bf8(a8i, b8i, 0, c8f, false, true); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x64_fp8_bf8' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x64_bf8_fp8(a8i, b8i, 0, c8f, false, true); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x64_bf8_fp8' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x64_bf8_bf8(a8i, b8i, 0, c8f, false, true); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x64_bf8_bf8' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8h = __builtin_amdgcn_wmma_f16_16x16x64_fp8_fp8(a8i, b8i, 0, c8h, false, true); // expected-error {{'__builtin_amdgcn_wmma_f16_16x16x64_fp8_fp8' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8h = __builtin_amdgcn_wmma_f16_16x16x64_fp8_bf8(a8i, b8i, 0, c8h, false, true); // expected-error {{'__builtin_amdgcn_wmma_f16_16x16x64_fp8_bf8' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8h = __builtin_amdgcn_wmma_f16_16x16x64_bf8_fp8(a8i, b8i, 0, c8h, false, true); // expected-error {{'__builtin_amdgcn_wmma_f16_16x16x64_bf8_fp8' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8h = __builtin_amdgcn_wmma_f16_16x16x64_bf8_bf8(a8i, b8i, 0, c8h, false, true); // expected-error {{'__builtin_amdgcn_wmma_f16_16x16x64_bf8_bf8' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8i = __builtin_amdgcn_wmma_i32_16x16x64_iu8(0, a8i, 0, b8i, c8i, false, true); // expected-error {{'__builtin_amdgcn_wmma_i32_16x16x64_iu8' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8h = __builtin_amdgcn_wmma_f16_16x16x128_fp8_fp8(a16i, b16i, 0, c8h, false, true); // expected-error {{'__builtin_amdgcn_wmma_f16_16x16x128_fp8_fp8' needs target feature wmma-16x16x128fp8-insts,wavefrontsize32}}
  *out8h = __builtin_amdgcn_wmma_f16_16x16x128_fp8_bf8(a16i, b16i, 0, c8h, false, true); // expected-error {{'__builtin_amdgcn_wmma_f16_16x16x128_fp8_bf8' needs target feature wmma-16x16x128fp8-insts,wavefrontsize32}}
  *out8h = __builtin_amdgcn_wmma_f16_16x16x128_bf8_fp8(a16i, b16i, 0, c8h, false, true); // expected-error {{'__builtin_amdgcn_wmma_f16_16x16x128_bf8_fp8' needs target feature wmma-16x16x128fp8-insts,wavefrontsize32}}
  *out8h = __builtin_amdgcn_wmma_f16_16x16x128_bf8_bf8(a16i, b16i, 0, c8h, false, true); // expected-error {{'__builtin_amdgcn_wmma_f16_16x16x128_bf8_bf8' needs target feature wmma-16x16x128fp8-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x128_f8f6f4(1, a16i, 2, b16i, 0, c8f); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x128_f8f6f4' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x128_fp8_fp8(a16i, b16i, 0, c8f, true, true); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x128_fp8_fp8' needs target feature wmma-16x16x128fp8-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x128_fp8_bf8(a16i, b16i, 0, c8f, false, true); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x128_fp8_bf8' needs target feature wmma-16x16x128fp8-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x128_bf8_fp8(a16i, b16i, 0, c8f, false, true); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x128_bf8_fp8' needs target feature wmma-16x16x128fp8-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x128_bf8_bf8(a16i, b16i, 0, c8f, false, true); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x128_bf8_bf8' needs target feature wmma-16x16x128fp8-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(1, a16i, 2, b16i, 0, c8f, 1, 2, scale0, 2, 1, scale1, 0, 1); // expected-error {{'__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4(1, a16i, 2, b16i, 0, c8f, 1, 2, scale16_0, 2, 1, scale16_1, 0, 1); // expected-error {{'__builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8f = __builtin_amdgcn_wmma_f32_16x16x32_f16(0, a16h, 0, b16h, 0, c8f, false, true); // expected-error {{'__builtin_amdgcn_wmma_f32_16x16x32_f16' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out8h = __builtin_amdgcn_wmma_f16_16x16x32_f16(0, a16h, 0, b16h, 0, c8h, false, true); // expected-error {{'__builtin_amdgcn_wmma_f16_16x16x32_f16' needs target feature wmma-n16-insts,wavefrontsize32}}
  *out16f = __builtin_amdgcn_wmma_f32_32x16x128_f4(a16i, b8i, 0, c16f); // expected-error {{'__builtin_amdgcn_wmma_f32_32x16x128_f4' needs target feature wmma-f4-insts,wavefrontsize32}}
  *out16f = __builtin_amdgcn_wmma_scale_f32_32x16x128_f4(a16i, b8i, 0, c16f, 1, 2, scale0, 2, 1, scale1, 0, 1); // expected-error {{'__builtin_amdgcn_wmma_scale_f32_32x16x128_f4' needs target feature wmma-f4-insts,wavefrontsize32}}
  *out16f = __builtin_amdgcn_wmma_scale16_f32_32x16x128_f4(a16i, b8i, 0, c16f, 1, 2, scale16_0, 2, 1, scale16_1, 0, 1); // expected-error {{'__builtin_amdgcn_wmma_scale16_f32_32x16x128_f4' needs target feature wmma-f4-insts,wavefrontsize32}}
}
