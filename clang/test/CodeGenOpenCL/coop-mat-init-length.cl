// Tests for coop_mat_init and coop_mat_length.
//
// RUN: %clang_cc1 -triple spirv64-unknown-unknown \
// RUN:   -cl-std=CL2.0 -cl-ext=+cl_khr_cooperative_matrix \
// RUN:   -finclude-default-header -fdeclare-opencl-builtins -emit-llvm -O0 \
// RUN:   -o - %s | FileCheck %s

#pragma OPENCL EXTENSION cl_khr_cooperative_matrix : enable

// Type definitions.
typedef float __attribute__((coop_mat(memory_scope_sub_group,
                                      16, 16,
                                      CLK_COOPERATIVE_MATRIX_A)))           MatA_t;
typedef float __attribute__((coop_mat(memory_scope_sub_group,
                                      16, 16,
                                      CLK_COOPERATIVE_MATRIX_B)))           MatB_t;
typedef float __attribute__((coop_mat(memory_scope_sub_group,
                                      16, 16,
                                      CLK_COOPERATIVE_MATRIX_ACCUMULATOR))) MatC_t;
typedef int   __attribute__((coop_mat(memory_scope_sub_group,
                                      16, 16,
                                      CLK_COOPERATIVE_MATRIX_A)))           MatA_int_t;

// coop_mat_init with float scalar input.
kernel void test_init_float(global float *out) {
    MatA_t a;
    a = coop_mat_init(a, 1.0f);
    (void)a;
}
// CHECK-LABEL: @{{.*}}test_init_float
// CHECK:         call spir_func target("spirv.CooperativeMatrixKHR"
// CHECK-SAME:    @__spirv_CompositeConstruct{{[^(]*}}(float {{.*}}1.000000e+00)

// coop_mat_init with integer scalar input.
kernel void test_init_int(void) {
    MatA_int_t m;
    m = coop_mat_init(m, 42);
    (void)m;
}
// CHECK-LABEL: @{{.*}}test_init_int
// CHECK:         call spir_func target("spirv.CooperativeMatrixKHR"
// CHECK-SAME:    @__spirv_CompositeConstruct{{[^(]*}}(i32 {{.*}}42)

// coop_mat_init with zero initialisation.
kernel void test_init_zero(void) {
    MatC_t acc;
    acc = coop_mat_init(acc, 0.0f);
    (void)acc;
}
// CHECK-LABEL: @{{.*}}test_init_zero
// CHECK:         call spir_func target("spirv.CooperativeMatrixKHR"
// CHECK-SAME:    @__spirv_CompositeConstruct{{[^(]*}}(float {{.*}}0.000000e+00)

// coop_mat_length test.
kernel void test_length(global unsigned int *out) {
    MatA_t a;
    a = coop_mat_init(a, 0.0f);
    unsigned int len = coop_mat_length(a);
    *out = len;
}
// CHECK-LABEL: @{{.*}}test_length
// CHECK:         call spir_func i32 @__spirv_CooperativeMatrixLengthKHR
// CHECK-SAME:    target("spirv.CooperativeMatrixKHR"

#define MAT(T) T __attribute__((coop_mat(memory_scope_sub_group, 16, 16, CLK_COOPERATIVE_MATRIX_A)))
typedef MAT(half)  MatA_half_t;
typedef MAT(char)  MatA_char_t;
typedef MAT(uchar) MatA_uchar_t;
typedef MAT(uint)  MatA_uint_t;

// CHECK-LABEL: @test_convert_fp_to_fp(
// CHECK:         call spir_func target("spirv.CooperativeMatrixKHR", float, 3, 16, 16, 0) @__spirv_FConvert_f16_sc3_16x16_u0_f32_sc3_16x16_u0(target("spirv.CooperativeMatrixKHR", half, 3, 16, 16, 0) %{{.*}})
MatA_t test_convert_fp_to_fp(MatA_half_t m) {
    MatA_t r;
    return coop_mat_init(r, m);
}

// CHECK-LABEL: @test_convert_fp_to_sint(
// CHECK:         call spir_func {{.*}} @__spirv_ConvertFToS_f32_sc3_16x16_u0_i32_sc3_16x16_u0(
MatA_int_t test_convert_fp_to_sint(MatA_t m) {
    MatA_int_t r;
    return coop_mat_init(r, m);
}

// CHECK-LABEL: @test_convert_fp_to_uint(
// CHECK:         call spir_func {{.*}} @__spirv_ConvertFToU_f32_sc3_16x16_u0_i32_sc3_16x16_u0(
MatA_uint_t test_convert_fp_to_uint(MatA_t m) {
    MatA_uint_t r;
    return coop_mat_init(r, m);
}

// CHECK-LABEL: @test_convert_sint_to_fp(
// CHECK:         call spir_func {{.*}} @__spirv_ConvertSToF_i32_sc3_16x16_u0_f32_sc3_16x16_u0(
MatA_t test_convert_sint_to_fp(MatA_int_t m) {
    MatA_t r;
    return coop_mat_init(r, m);
}

// CHECK-LABEL: @test_convert_uint_to_fp(
// CHECK:         call spir_func {{.*}} @__spirv_ConvertUToF_i32_sc3_16x16_u0_f32_sc3_16x16_u0(
MatA_t test_convert_uint_to_fp(MatA_uint_t m) {
    MatA_t r;
    return coop_mat_init(r, m);
}

// The source signedness selects sign or zero extension.
// CHECK-LABEL: @test_convert_char_to_uint(
// CHECK:         call spir_func {{.*}} @__spirv_SConvert_i8_sc3_16x16_u0_i32_sc3_16x16_u0(
MatA_uint_t test_convert_char_to_uint(MatA_char_t m) {
    MatA_uint_t r;
    return coop_mat_init(r, m);
}

// CHECK-LABEL: @test_convert_uchar_to_int(
// CHECK:         call spir_func {{.*}} @__spirv_UConvert_i8_sc3_16x16_u0_i32_sc3_16x16_u0(
MatA_int_t test_convert_uchar_to_int(MatA_uchar_t m) {
    MatA_int_t r;
    return coop_mat_init(r, m);
}

// CHECK-LABEL: @test_convert_sign_only(
// CHECK-NOT:     call
// CHECK:         ret target("spirv.CooperativeMatrixKHR", i32, 3, 16, 16, 0)
MatA_uint_t test_convert_sign_only(MatA_int_t m) {
    MatA_uint_t r;
    return coop_mat_init(r, m);
}
