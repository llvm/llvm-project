# RUN: llvm-mca -mtriple=amdgpu12.51 --instruction-tables < %s | FileCheck %s

# Both formats must be FP4 for the shorter latency.
# CHECK:      1  16  16.00 {{.*}} v_wmma_f32_16x16x128_f8f6f4
# CHECK-NEXT: 1  32  32.00 {{.*}} v_wmma_f32_16x16x128_f8f6f4
# CHECK-NEXT: 1  16  16.00 {{.*}} v_wmma_scale_f32_16x16x128_f8f6f4

v_wmma_f32_16x16x128_f8f6f4 v[0:7], v[8:15], v[16:23], v[24:31] matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP4
v_wmma_f32_16x16x128_f8f6f4 v[0:7], v[8:15], v[16:31], v[32:39] matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP8
v_wmma_scale_f32_16x16x128_f8f6f4 v[0:7], v[8:15], v[16:23], v[40:47], v1, v2 matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP4
